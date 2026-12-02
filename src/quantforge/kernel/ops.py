
"""Integer operator implementations and saturation evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

from ..graph.contracts import fail
from ..graph.tensor import IntVector, Vector
from ..quant.numeric import QMAX, QMIN, exact_float, nearest_even, snap
from ..quant.plan import Step

if TYPE_CHECKING:
    from .evidence import RoundingRecorder


@dataclass(frozen=True, slots=True)
class Saturation:
    values: int = 0
    below: int = 0
    above: int = 0

    @property
    def clipped(self) -> int:
        return self.below + self.above

    def merge(self, other: Saturation) -> Saturation:
        return Saturation(self.values + other.values, self.below + other.below,
                          self.above + other.above)

    def to_dict(self) -> dict[str, int]:
        return {"values": self.values, "below": self.below, "above": self.above}


def bound(raw: Iterable[int]) -> tuple[IntVector, Saturation]:
    below = 0
    above = 0
    result = []
    for value in raw:
        if value < QMIN:
            below += 1
            result.append(QMIN)
        elif value > QMAX:
            above += 1
            result.append(QMAX)
        else:
            result.append(value)
    return tuple(result), Saturation(len(result), below, above)


def encode(values: Vector, scale: float, *,
           recorder: RoundingRecorder | None = None,
           signal: str | None = None) -> tuple[IntVector, Saturation]:
    """Encode binary64 input values into int8 codes.

    Every value is rounded once from the exact ratio of the binary64 value
    over the scale.  When a recorder is supplied each exact pre-rounding
    ratio is classified for ``signal``; the rounding itself is unchanged.
    """
    unit = exact_float(scale)
    result = []
    below = 0
    above = 0
    for value in values:
        exact = exact_float(value) / unit
        if recorder is not None and signal is not None:
            recorder.record(signal, exact.numerator, exact.denominator)
        rounded = snap(exact)
        if rounded < QMIN:
            below += 1
            result.append(QMIN)
        elif rounded > QMAX:
            above += 1
            result.append(QMAX)
        else:
            result.append(rounded)
    return tuple(result), Saturation(len(result), below, above)


def _record_round(recorder: RoundingRecorder | None, signal: str,
                  numerator: int, denominator: int) -> int:
    if recorder is not None:
        recorder.record(signal, numerator, denominator)
    return nearest_even(numerator, denominator)


def _dense_raw(step: Step, inputs: IntVector,
               recorder: RoundingRecorder | None = None) -> IntVector:
    params = step.node.dense
    assert params is not None
    signal = step.node.name
    output = []
    for row, bias, ratio in zip(params.weights, params.bias, step.ratios, strict=True):
        accumulator = bias + sum(
            value * coefficient for value, coefficient in zip(inputs, row, strict=True)
        )
        output.append(_record_round(recorder, signal,
                                    ratio.numerator * accumulator, ratio.denominator))
    return tuple(output)


def apply(step: Step, inputs: tuple[IntVector, ...], *,
          recorder: RoundingRecorder | None = None) -> tuple[IntVector, Saturation]:
    op = step.node.op
    signal = step.node.name
    if op == "dense":
        return bound(_dense_raw(step, inputs[0], recorder))
    if op == "relu":
        ratio = step.ratios[0]
        return bound(tuple(
            _record_round(recorder, signal,
                          ratio.numerator * max(0, item), ratio.denominator)
            for item in inputs[0]
        ))
    if op == "identity":
        ratio = step.ratios[0]
        return bound(tuple(
            _record_round(recorder, signal, ratio.numerator * item, ratio.denominator)
            for item in inputs[0]
        ))
    if op == "concat":
        return bound(tuple(
            _record_round(recorder, signal, ratio.numerator * item, ratio.denominator)
            for source, ratio in zip(inputs, step.ratios, strict=True)
            for item in source
        ))
    if op == "add":
        ratio = step.add_ratio
        assert ratio is not None
        return bound(tuple(
            _record_round(recorder, signal,
                          ratio.left * left + ratio.right * right, ratio.denominator)
            for left, right in zip(*inputs, strict=True)
        ))
    fail("unsupported", f"kernel.{step.node.name}", op)
