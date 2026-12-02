
"""Propagate legal code intervals through a prepared integer graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..graph.contracts import fail
from ..quant import IntModel, prepare
from ..quant.numeric import QMAX, QMIN, clip
from ..quant.plan import Step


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
class ChannelBound:
    channel: int
    rounded: Interval
    clipped: Interval
    accumulator: Interval | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "rounded": self.rounded.to_list(),
            "clipped": self.clipped.to_list(),
            "possible_below": self.rounded.below,
            "possible_above": self.rounded.above,
            "dense_accumulator": None if self.accumulator is None else self.accumulator.to_list(),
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

    def to_dict(self, *, include_channels: bool = False) -> dict[str, Any]:
        return {
            "model_digest": self.model_digest,
            "signals": [item.to_dict(include_channels=include_channels) for item in self.signals],
        }


def _cast(channel: int, raw: Interval, accumulator: Interval | None = None) -> ChannelBound:
    return ChannelBound(channel, raw, raw.bounded(), accumulator)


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
        bounds.append(_cast(index, rounded, accumulator))
    return tuple(bounds)


def _ordinary(step: Step, sources: tuple[tuple[Interval, ...], ...]) -> tuple[ChannelBound, ...]:
    node = step.node
    if node.op == "add":
        if step.add_ratios is not None:
            return tuple(_cast(index, Interval(ratio.round(left.low, right.low),
                                               ratio.round(left.high, right.high)))
                         for index, (left, right, ratio) in enumerate(
                             zip(sources[0], sources[1], step.add_ratios, strict=True)))
        conversion = step.add_ratio
        assert conversion is not None
        return tuple(_cast(index, Interval(conversion.round(left.low, right.low),
                                           conversion.round(left.high, right.high)))
                     for index, (left, right) in enumerate(zip(*sources, strict=True)))
    if node.op == "relu":
        if step.channel_ratios is not None:
            return tuple(_cast(index, Interval(ratio.round(max(item.low, 0)),
                                               ratio.round(max(item.high, 0))))
                         for index, (item, ratio) in enumerate(
                             zip(sources[0], step.channel_ratios, strict=True)))
        conversion = step.ratios[0]
        return tuple(_cast(index, Interval(conversion.round(max(item.low, 0)),
                                           conversion.round(max(item.high, 0))))
                     for index, item in enumerate(sources[0]))
    if node.op == "identity":
        if step.channel_ratios is not None:
            return tuple(_cast(index, Interval(ratio.round(item.low), ratio.round(item.high)))
                         for index, (item, ratio) in enumerate(
                             zip(sources[0], step.channel_ratios, strict=True)))
        conversion = step.ratios[0]
        return tuple(_cast(index, Interval(conversion.round(item.low), conversion.round(item.high)))
                     for index, item in enumerate(sources[0]))
    if node.op == "concat":
        if step.flat_ratios is not None:
            flattened = [item for source in sources for item in source]
            return tuple(_cast(index, Interval(ratio.round(item.low), ratio.round(item.high)))
                         for index, (item, ratio) in enumerate(
                             zip(flattened, step.flat_ratios, strict=True)))
        intervals = (
            Interval(conversion.round(item.low), conversion.round(item.high))
            for conversion, source in zip(step.ratios, sources, strict=True)
            for item in source
        )
        return tuple(_cast(index, interval) for index, interval in enumerate(intervals))
    fail("unsupported", f"preflight.{node.name}", node.op)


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
    signals = [SignalBound(name, "input", tuple(_cast(index, interval)
                                               for index, interval in enumerate(entries)))
               for name, entries in values.items()]
    for step in prepare(model).steps:
        node = step.node
        sources = tuple(values[name] for name in node.inputs)
        bounds = _dense(step, sources[0]) if node.dense is not None else _ordinary(step, sources)
        signals.append(SignalBound(node.name, node.op, bounds))
        values[node.name] = tuple(item.clipped for item in bounds)
    return Preflight(model.digest, tuple(signals))
