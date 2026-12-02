
"""Integer operator implementations and saturation evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..graph.contracts import fail
from ..graph.tensor import IntVector, Vector
from ..quant.numeric import QMAX, QMIN, ScaleSpec, exact_float, snap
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


def encode(values: Vector, scale: ScaleSpec) -> tuple[IntVector, Saturation]:
    if isinstance(scale, tuple):
        raw = (
            snap(exact_float(value) / exact_float(scale[channel]))
            for channel, value in enumerate(values)
        )
    else:
        unit = exact_float(scale)
        raw = (snap(exact_float(value) / unit) for value in values)
    return bound(raw)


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


def apply(step: Step, inputs: tuple[IntVector, ...]) -> tuple[IntVector, Saturation]:
    op = step.node.op
    if op == "dense":
        return bound(_dense_raw(step, inputs[0]))
    if op == "relu":
        if step.channel_ratios is not None:
            return bound(ratio.round(max(0, item))
                          for item, ratio in zip(inputs[0], step.channel_ratios, strict=True))
        ratio = step.ratios[0]
        return bound(ratio.round(max(0, item)) for item in inputs[0])
    if op == "identity":
        if step.channel_ratios is not None:
            return bound(ratio.round(item)
                         for item, ratio in zip(inputs[0], step.channel_ratios, strict=True))
        ratio = step.ratios[0]
        return bound(ratio.round(item) for item in inputs[0])
    if op == "concat":
        if step.flat_ratios is not None:
            flattened = (item for source in inputs for item in source)
            return bound(ratio.round(item)
                         for item, ratio in zip(flattened, step.flat_ratios, strict=True))
        return bound(ratio.round(item)
                     for source, ratio in zip(inputs, step.ratios, strict=True)
                     for item in source)
    if op == "add":
        if step.add_ratios is not None:
            # One physical-unit sum and exactly one nearest-even rounding per
            # channel, using that channel's own left/right/output scales.
            return bound(ratio.round(left, right)
                         for left, right, ratio in zip(inputs[0], inputs[1],
                                                        step.add_ratios, strict=True))
        ratio = step.add_ratio
        assert ratio is not None
        return bound(ratio.round(left, right) for left, right in zip(*inputs, strict=True))
    fail("unsupported", f"kernel.{step.node.name}", op)
