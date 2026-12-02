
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
    """Accumulate each channel as an exact integer over a tiled product table.

    The coefficients are visited in rectangular tiles of at most
    ``step.tile.rows`` channels by ``step.tile.columns`` inputs.  No tile is
    larger than the plan's temporary workspace budget, and the running
    accumulator is a Python integer, so the result, the nearest-even
    requantization and both saturation directions do not depend on the tiling
    or on the input width parity.
    """
    params = step.node.dense
    tile = step.tile
    assert params is not None and tile is not None
    width = len(inputs)
    raw = [0] * len(params.weights)
    for start in range(0, len(params.weights), tile.rows):
        stop = min(start + tile.rows, len(params.weights))
        totals = list(params.bias[start:stop])
        for column in range(0, width, tile.columns):
            end = min(column + tile.columns, width)
            products = [[inputs[index] * weights[index]
                         for index in range(column, end)]
                        for weights in params.weights[start:stop]]
            for offset, row in enumerate(products):
                totals[offset] += sum(row)
        for offset, (total, ratio) in enumerate(zip(totals, step.ratios[start:stop],
                                                   strict=True)):
            raw[start + offset] = ratio.round(total)
    return tuple(raw)


def apply(step: Step, inputs: tuple[IntVector, ...]) -> tuple[IntVector, Saturation]:
    op = step.node.op
    if op == "dense":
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
