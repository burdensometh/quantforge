
"""Absolute and optional relative error aggregates used by reports."""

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


def _aggregate(items: list[float]) -> ErrorStats:
    count = len(items)
    if not count:
        return ErrorStats(0, None, None, None)
    maximum = max(items)
    if maximum == 0:
        return ErrorStats(count, 0.0, 0.0, 0.0)
    scaled = [value / maximum for value in items]
    average = math.fsum(scaled) / count
    energy = math.fsum(value * value for value in scaled) / count
    return ErrorStats(count, maximum, maximum * average, maximum * math.sqrt(energy))


def check_floor(value: Any, location: str) -> float:
    floor = finite(value, location)
    if floor <= 0:
        fail("limit", location, "relative floor must be positive")
    return floor


class ErrorBuffer:
    """Collect absolute errors, and relative errors when a floor is given.

    A relative error divides the absolute error by the larger of the
    floating reference magnitude and the caller-supplied positive floor.
    """

    def __init__(self, floor: float | None = None) -> None:
        self._items: list[float] = []
        self._relative: list[float] | None = None
        self._floor = floor
        if floor is not None:
            self._floor = check_floor(floor, "comparison.relative_floor")
            self._relative = []

    @property
    def relative(self) -> bool:
        return self._relative is not None

    def add(self, reference: Vector, candidate: Vector, location: str) -> None:
        if len(reference) != len(candidate):
            fail("width", location, "comparison vectors differ in width")
        for expected, actual in zip(reference, candidate, strict=True):
            delta = abs(expected - actual)
            if not math.isfinite(delta):
                fail("error-overflow", location, "absolute error cannot be represented")
            self._items.append(delta)
            if self._relative is not None:
                assert self._floor is not None
                scaled = delta / max(abs(expected), self._floor)
                if not math.isfinite(scaled):
                    fail("error-overflow", location, "relative error cannot be represented")
                self._relative.append(scaled)

    def finish(self) -> ErrorStats:
        return _aggregate(self._items)

    def finish_relative(self) -> ErrorStats:
        if self._relative is None:
            fail("relative", "comparison", "relative errors were not collected")
        return _aggregate(self._relative)
