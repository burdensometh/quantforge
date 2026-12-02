
"""Propagate legal code intervals through a prepared integer graph.

Most operators are bounded with independent operand intervals, which is
sound but can be loose. An ``add`` of two Dense branches that consume the
*same* input signal admits a tighter bound: when neither branch rounds nor
clips its requantization and the per-channel effective coefficients are
exact opposites in the Add's common units, the shared input cancels and only
the two biases survive. Every bound records the basis used so an integer
audit can read the preflight evidence and check it against real codes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..graph.contracts import fail
from ..quant import IntModel, prepare
from ..quant.numeric import QMAX, QMIN, clip, nearest_even
from ..quant.plan import Step

CONSERVATIVE = "conservative"
CANCELLATION = "cancellation"
INPUT = "input"


@dataclass(frozen=True, slots=True)
class Interval:
    low: int
    high: int

    def to_list(self) -> list[int]:
        return [self.low, self.high]

    def bounded(self) -> Interval:
        return Interval(clip(self.low), clip(self.high))

    def multiply(self, factor: int) -> Interval:
        lower = self.low * factor
        upper = self.high * factor
        return Interval(min(lower, upper), max(lower, upper))

    @property
    def below(self) -> bool:
        return self.low < QMIN

    @property
    def above(self) -> bool:
        return self.high > QMAX


FULL = Interval(QMIN, QMAX)


@dataclass(frozen=True, slots=True)
class CancellationEvidence:
    """Why a shared-input Add channel could (or could not) be tightened."""

    shared_input: str | None
    left_branch: str | None
    right_branch: str | None
    left_exact: bool
    right_exact: bool
    left_unclipped: bool
    right_unclipped: bool
    coefficients_opposed: bool
    effective_left: tuple[int, ...]
    effective_right: tuple[int, ...]

    @property
    def applicable(self) -> bool:
        return (
            self.shared_input is not None
            and self.left_exact
            and self.right_exact
            and self.left_unclipped
            and self.right_unclipped
            and self.coefficients_opposed
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "shared_input": self.shared_input,
            "left_branch": self.left_branch,
            "right_branch": self.right_branch,
            "left_exact": self.left_exact,
            "right_exact": self.right_exact,
            "left_unclipped": self.left_unclipped,
            "right_unclipped": self.right_unclipped,
            "coefficients_opposed": self.coefficients_opposed,
            "effective_left": list(self.effective_left),
            "effective_right": list(self.effective_right),
            "applicable": self.applicable,
        }


@dataclass(frozen=True, slots=True)
class ChannelBound:
    channel: int
    rounded: Interval
    clipped: Interval
    accumulator: Interval | None = None
    basis: str = CONSERVATIVE
    detail: str = "independent operand intervals"
    cancellation: CancellationEvidence | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "basis": self.basis,
            "detail": self.detail,
            "rounded": self.rounded.to_list(),
            "clipped": self.clipped.to_list(),
            "possible_below": self.rounded.below,
            "possible_above": self.rounded.above,
            "dense_accumulator": None if self.accumulator is None else self.accumulator.to_list(),
            "cancellation": None if self.cancellation is None else self.cancellation.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class SignalBound:
    name: str
    operation: str
    bounds: tuple[ChannelBound, ...]

    def to_dict(self, *, include_channels: bool) -> dict[str, Any]:
        data = {
            "id": self.name,
            "op": self.operation,
            "width": len(self.bounds),
            "basis": [entry.basis for entry in self.bounds],
            "rounded": [min(item.rounded.low for item in self.bounds),
                        max(item.rounded.high for item in self.bounds)],
            "codes": [min(item.clipped.low for item in self.bounds),
                      max(item.clipped.high for item in self.bounds)],
            "channels_with_possible_below": sum(item.rounded.below for item in self.bounds),
            "channels_with_possible_above": sum(item.rounded.above for item in self.bounds),
        }
        if include_channels:
            data["channels"] = [entry.to_dict() for entry in self.bounds]
        return data


@dataclass(frozen=True, slots=True)
class Preflight:
    model_digest: str
    signals: tuple[SignalBound, ...]

    def channel_map(self) -> dict[str, tuple[ChannelBound, ...]]:
        return {item.name: item.bounds for item in self.signals}

    def to_dict(self, *, include_channels: bool = False) -> dict[str, Any]:
        return {
            "model_digest": self.model_digest,
            "signals": [item.to_dict(include_channels=include_channels) for item in self.signals],
        }


def _cast(channel: int, raw: Interval, accumulator: Interval | None = None,
          *, basis: str = CONSERVATIVE, detail: str = "independent operand intervals",
          cancellation: CancellationEvidence | None = None) -> ChannelBound:
    return ChannelBound(channel, raw, raw.bounded(), accumulator, basis, detail, cancellation)


def _is_identity_rescale(ratio: Any) -> bool:
    """True when the branch requantization is an exact, rounding-free identity.

    Exact cancellation is only valid when a Dense branch's requantization
    neither rounds nor changes the code magnitude before the Add, so the Add
    sees the raw accumulator unchanged. That requires an identity rescale
    (``numerator == denominator``); an integral but scaling ratio such as
    ``2/1`` is rounding-free yet doubles every code and must not qualify. An
    identity map is exact for every integer, so no interval check is needed.
    """

    return ratio.numerator == ratio.denominator


def _dense(step: Step, inputs: tuple[Interval, ...]) -> tuple[ChannelBound, ...]:
    params = step.node.dense
    assert params is not None
    bounds = []
    for index, (row, bias, ratio) in enumerate(zip(params.weights, params.bias, step.ratios, strict=True)):
        lower = bias
        upper = bias
        for item, coefficient in zip(inputs, row, strict=True):
            product = item.multiply(coefficient)
            lower += product.low
            upper += product.high
        accumulator = Interval(lower, upper)
        rounded = Interval(ratio.round(lower), ratio.round(upper))
        exact = _is_identity_rescale(ratio)
        unclipped = not rounded.below and not rounded.above
        if exact and unclipped:
            detail = "requantization is exact and stays inside the int8 range"
        elif not exact:
            detail = "requantization may round, so downstream cancellation is not exact"
        else:
            detail = "requantized values may clip, so downstream cancellation is not exact"
        bounds.append(_cast(index, rounded, accumulator, detail=detail))
    return tuple(bounds)


def _ordinary(step: Step, sources: tuple[tuple[Interval, ...], ...]) -> tuple[ChannelBound, ...]:
    node = step.node
    if node.op == "add":
        conversion = step.add_ratio
        assert conversion is not None
        return tuple(_cast(index, Interval(conversion.round(left.low, right.low),
                                           conversion.round(left.high, right.high)))
                     for index, (left, right) in enumerate(zip(*sources, strict=True)))
    if node.op == "relu":
        conversion = step.ratios[0]
        return tuple(_cast(index, Interval(conversion.round(max(item.low, 0)),
                                           conversion.round(max(item.high, 0))))
                     for index, item in enumerate(sources[0]))
    if node.op in ("identity", "concat"):
        intervals = (
            Interval(conversion.round(item.low), conversion.round(item.high))
            for conversion, source in zip(step.ratios, sources, strict=True)
            for item in source
        )
        return tuple(_cast(index, interval) for index, interval in enumerate(intervals))
    fail("unsupported", f"preflight.{node.name}", node.op)


def _is_dense(node: Any) -> bool:
    return node is not None and node.op == "dense" and node.dense is not None


def _cancellation_evidence(model: IntModel, step: Step, steps_by_name: Mapping[str, Step],
                           producer_bounds: Mapping[str, tuple[ChannelBound, ...]],
                           ) -> tuple[CancellationEvidence, ...]:
    """Build per-channel evidence for exact shared-input Add cancellation."""

    node = step.node
    conversion = step.add_ratio
    assert conversion is not None
    left_node = model.node(node.inputs[0])
    right_node = model.node(node.inputs[1])
    width = node.width
    shared = (
        _is_dense(left_node) and _is_dense(right_node)
        and left_node.inputs[0] == right_node.inputs[0]
    )
    if not shared:
        return tuple(
            CancellationEvidence(None, node.inputs[0], node.inputs[1],
                                 False, False, False, False, False, (), ())
            for _ in range(width)
        )

    left_params = left_node.dense
    right_params = right_node.dense
    left_bounds = producer_bounds[left_node.name]
    right_bounds = producer_bounds[right_node.name]
    records = []
    for channel in range(width):
        left_bound = left_bounds[channel]
        right_bound = right_bounds[channel]
        left_ratio = steps_by_name[left_node.name].ratios[channel]
        right_ratio = steps_by_name[right_node.name].ratios[channel]
        left_exact = (left_bound.accumulator is not None
                      and _is_identity_rescale(left_ratio))
        right_exact = (right_bound.accumulator is not None
                       and _is_identity_rescale(right_ratio))
        left_unclipped = not left_bound.rounded.below and not left_bound.rounded.above
        right_unclipped = not right_bound.rounded.below and not right_bound.rounded.above
        effective_left = tuple(conversion.left * coefficient
                               for coefficient in left_params.weights[channel])
        effective_right = tuple(conversion.right * coefficient
                                for coefficient in right_params.weights[channel])
        opposed = len(effective_left) == len(effective_right) and all(
            pair_left + pair_right == 0
            for pair_left, pair_right in zip(effective_left, effective_right, strict=True)
        )
        records.append(CancellationEvidence(
            left_node.inputs[0], left_node.name, right_node.name,
            left_exact, right_exact, left_unclipped, right_unclipped, opposed,
            effective_left, effective_right,
        ))
    return tuple(records)


def _fallback_reason(record: CancellationEvidence) -> str:
    if record.shared_input is None:
        return "conservative bound: branches do not share one input signal"
    failures = []
    if not record.left_exact or not record.right_exact:
        failures.append("a branch rescale rounds")
    if not record.left_unclipped or not record.right_unclipped:
        failures.append("a branch may clip")
    if not record.coefficients_opposed:
        failures.append("effective coefficients are not exact opposites")
    return "conservative bound: " + ", ".join(failures)


def _add_bounds(model: IntModel, step: Step, steps_by_name: Mapping[str, Step],
                sources: tuple[tuple[Interval, ...], ...],
                producer_bounds: Mapping[str, tuple[ChannelBound, ...]],
                ) -> tuple[ChannelBound, ...]:
    node = step.node
    conversion = step.add_ratio
    assert conversion is not None
    evidence = _cancellation_evidence(model, step, steps_by_name, producer_bounds)
    left_node = model.node(node.inputs[0])
    right_node = model.node(node.inputs[1])
    bounds = []
    for index, (left, right, record) in enumerate(zip(*sources, evidence, strict=True)):
        conservative = Interval(conversion.round(left.low, right.low),
                                conversion.round(left.high, right.high))
        if record.applicable:
            # The shared input cancels exactly; only the two biases survive,
            # combined through the Add's single rounding.
            numerator = (conversion.left * left_node.dense.bias[index]
                         + conversion.right * right_node.dense.bias[index])
            tight_value = nearest_even(numerator, conversion.denominator)
            tight = Interval(tight_value, tight_value)
            bounds.append(_cast(
                index, tight,
                basis=CANCELLATION,
                detail=("shared input cancels: exact unclipped rescales and opposed "
                        "coefficients leave only the two biases"),
                cancellation=record,
            ))
        else:
            bounds.append(_cast(index, conservative,
                                detail=_fallback_reason(record), cancellation=record))
    return tuple(bounds)


def _inputs(model: IntModel, request: Mapping[str, Any]) -> dict[str, tuple[Interval, ...]]:
    expected = {port.name for port in model.inputs}
    if request.keys() - expected:
        names = sorted(request.keys() - expected, key=str)
        fail("input-ports", "preflight", f"unexpected inputs {names}")
    result = {}
    for port in model.inputs:
        if port.name not in request:
            result[port.name] = (FULL,) * port.width
            continue
        path = f"preflight.{port.name}"
        raw = request[port.name]
        if not isinstance(raw, (list, tuple)) or len(raw) != port.width:
            fail("width", path, f"expected {port.width} code intervals")
        values = []
        for index, pair in enumerate(raw):
            location = f"{path}[{index}]"
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                fail("length", location, "expected inclusive lower and upper code")
            low, high = pair
            if type(low) is not int or type(high) is not int or not QMIN <= low <= high <= QMAX:
                fail("bounds", location, f"expected an ordered interval in [{QMIN}, {QMAX}]")
            values.append(Interval(low, high))
        result[port.name] = tuple(values)
    return result


def preflight(model: IntModel, constraints: Mapping[str, Any] | None = None) -> Preflight:
    if constraints is not None and not isinstance(constraints, Mapping):
        fail("type", "preflight", "constraints must be an input object")
    values = _inputs(model, constraints or {})
    signals = [SignalBound(name, "input", tuple(
                   _cast(index, interval, basis=INPUT, detail="declared input code interval")
                   for index, interval in enumerate(entries)))
               for name, entries in values.items()]
    producer_bounds: dict[str, tuple[ChannelBound, ...]] = {
        signal.name: signal.bounds for signal in signals
    }
    plan = prepare(model)
    steps_by_name = {step.node.name: step for step in plan.steps}
    for step in plan.steps:
        node = step.node
        sources = tuple(values[name] for name in node.inputs)
        if node.dense is not None:
            bounds = _dense(step, sources[0])
        elif node.op == "add":
            bounds = _add_bounds(model, step, steps_by_name, sources, producer_bounds)
        else:
            bounds = _ordinary(step, sources)
        signals.append(SignalBound(node.name, node.op, bounds))
        producer_bounds[node.name] = bounds
        values[node.name] = tuple(item.clipped for item in bounds)
    return Preflight(model.digest, tuple(signals))
