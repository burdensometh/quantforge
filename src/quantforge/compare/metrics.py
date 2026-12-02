
"""Absolute error aggregates used by v1 reports."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from ..graph.contracts import fail, fields, finite, integer, member
from ..graph.tensor import Vector


@dataclass(frozen=True, slots=True)
class ErrorStats:
    values: int
    maximum: float | None
    mean: float | None
    root_mean_square: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "values": self.values,
            "max_abs": self.maximum,
            "mean_abs": self.mean,
            "rms": self.root_mean_square,
        }

    @classmethod
    def from_dict(cls, value: Any, location: str) -> ErrorStats:
        obj = fields(value, location, {"values", "max_abs", "mean_abs", "rms"})
        size = integer(obj["values"], member(location, "values"), minimum=0)
        labels = ("max_abs", "mean_abs", "rms")
        if size == 0:
            if any(obj[key] is not None for key in labels):
                fail("error-stats", location, "empty observations must have null errors")
            return cls(0, None, None, None)
        maximum, mean, root = (finite(obj[key], member(location, key)) for key in labels)
        if min(maximum, mean, root) < 0:
            fail("error-stats", location, "absolute errors must be nonnegative")
        tolerance = math.ulp(maximum) * 4
        if mean - maximum > tolerance or root - maximum > tolerance or mean - root > tolerance:
            fail("error-stats", location, "mean, RMS and maximum are inconsistent")
        return cls(size, maximum, mean, root)


class ErrorBuffer:
    """Collect absolute errors to produce consistent batch aggregates.

    Each scalar error carries the sample row weight it belongs to. The
    unweighted (weight-one) finish keeps the original scaled fsum algorithm
    so ordinary v1 reports are numerically unchanged; weighted streams use
    the same stable scaling with integer weights.
    """

    def __init__(self) -> None:
        self._items: list[float] = []
        self._weights: list[int] = []
        self._weighted = False

    def add(self, reference: Vector, candidate: Vector, location: str,
            *, weight: int = 1) -> None:
        if type(weight) is not int or weight < 0:
            fail("weight", location, "comparison weight must be a non-negative integer")
        if len(reference) != len(candidate):
            fail("width", location, "comparison vectors differ in width")
        for expected, actual in zip(reference, candidate, strict=True):
            delta = abs(expected - actual)
            if not math.isfinite(delta):
                fail("error-overflow", location, "absolute error cannot be represented")
            self._items.append(delta)
            self._weights.append(weight)
        if weight != 1:
            self._weighted = True

    def finish(self, location: str = "comparison") -> ErrorStats:
        count = len(self._items)
        if not count:
            return ErrorStats(0, None, None, None)
        if not self._weighted:
            return self._finish_unweighted(count)
        return self._finish_weighted(location)

    def _finish_unweighted(self, count: int) -> ErrorStats:
        maximum = max(self._items)
        if maximum == 0:
            return ErrorStats(count, 0.0, 0.0, 0.0)
        scaled = [value / maximum for value in self._items]
        average = math.fsum(scaled) / count
        energy = math.fsum(value * value for value in scaled) / count
        return ErrorStats(count, maximum, maximum * average, maximum * math.sqrt(energy))

    def _finish_weighted(self, location: str) -> ErrorStats:
        weight_total = sum(self._weights)
        positive = [
            (value, weight)
            for value, weight in zip(self._items, self._weights, strict=True)
            if weight > 0
        ]
        if not positive:
            # Every observed row has weight zero: nothing contributes.
            return ErrorStats(0, None, None, None)
        maximum = max(value for value, _ in positive)
        if maximum == 0:
            return ErrorStats(weight_total, 0.0, 0.0, 0.0)
        try:
            mean_scaled = math.fsum(
                (value / maximum) * weight for value, weight in positive
            ) / weight_total
            energy_scaled = math.fsum(
                ((value / maximum) * (value / maximum)) * weight
                for value, weight in positive
            ) / weight_total
        except OverflowError:
            fail("weight-overflow", location, "weighted aggregate exceeds binary64 range")
        mean = maximum * mean_scaled
        root_mean_square = maximum * math.sqrt(energy_scaled)
        return ErrorStats(weight_total, maximum, mean, root_mean_square)
