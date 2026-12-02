
"""Integer operator implementations and saturation evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..graph.contracts import fail
from ..graph.tensor import IntVector, Vector
from ..quant.numeric import QMAX, QMIN, exact_float, snap
from ..quant.plan import Step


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


def encode(values: Vector, scale: float) -> tuple[IntVector, Saturation]:
    unit = exact_float(scale)
    return bound(snap(exact_float(value) / unit) for value in values)


def _dense_raw(step: Step, inputs: IntVector) -> IntVector:
    params = step.node.dense
    assert params is not None
    terms = tuple(tuple(value * coefficient for value, coefficient in
                        zip(inputs, weights, strict=True))
                  for weights in params.weights)
    return tuple(
        ratio.round(bias + sum(row))
        for row, bias, ratio in zip(terms, params.bias, step.ratios, strict=True)
    )


def _fallback_raw(step: Step, inputs: IntVector) -> IntVector:
    """Evaluate one Dense layer from dequantized integer inputs and source weights.

    Each integer input code becomes its binary64 dequantized value. The
    accumulator sums the exact binary64 operands in physical units. The
    result is requantized once at the layer's compiled integer output scale
    before saturation.
    """
    params = step.node.dense
    assert params is not None
    fallback = params.fallback
    path = step.float_path
    assert fallback is not None and path is not None
    target = exact_float(path.output_scale)
    physical = tuple(exact_float(value * path.input_scale) for value in inputs)
    rows = []
    for coefficients, bias in zip(fallback.weights, fallback.bias, strict=True):
        accumulator = exact_float(bias)
        for value, coefficient in zip(physical, coefficients, strict=True):
            accumulator += value * exact_float(coefficient)
        rows.append(snap(accumulator / target))
    return tuple(rows)


def apply(step: Step, inputs: tuple[IntVector, ...]) -> tuple[IntVector, Saturation]:
    op = step.node.op
    if op == "dense":
        if step.float_path is not None:
            return bound(_fallback_raw(step, inputs[0]))
        return bound(_dense_raw(step, inputs[0]))
    if op == "relu":
        ratio = step.ratios[0]
        return bound(ratio.round(max(0, item)) for item in inputs[0])
    if op == "identity":
        ratio = step.ratios[0]
        return bound(ratio.round(item) for item in inputs[0])
    if op == "concat":
        return bound(ratio.round(item)
                     for source, ratio in zip(inputs, step.ratios, strict=True)
                     for item in source)
    if op == "add":
        ratio = step.add_ratio
        assert ratio is not None
        return bound(ratio.round(left, right) for left, right in zip(*inputs, strict=True))
    fail("unsupported", f"kernel.{step.node.name}", op)
