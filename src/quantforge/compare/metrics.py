
"""Absolute error aggregates used by v1 reports."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from ..graph.contracts import fail, fields, finite, integer, member
from ..graph.tensor import Vector


def chunk_rows(value: Any, location: str = "chunk-rows") -> int:
    """Validate a batch row cap. ``None`` means no cap (single batch)."""
    if value is None:
        return 0
    if type(value) is not int or not 1 <= value <= 1_000_000:
        fail("bounds", location, "expected an integer from 1 through 1000000")
    return value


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
    """Collect absolute errors to produce consistent batch aggregates."""

    def __init__(self) -> None:
        self._items: list[float] = []

    def add(self, reference: Vector, candidate: Vector, location: str) -> None:
        if len(reference) != len(candidate):
            fail("width", location, "comparison vectors differ in width")
        for expected, actual in zip(reference, candidate, strict=True):
            delta = abs(expected - actual)
            if not math.isfinite(delta):
                fail("error-overflow", location, "absolute error cannot be represented")
            self._items.append(delta)

    def finish(self) -> ErrorStats:
        count = len(self._items)
        if not count:
            return ErrorStats(0, None, None, None)
        maximum = max(self._items)
        if maximum == 0:
            return ErrorStats(count, 0.0, 0.0, 0.0)
        scaled = [value / maximum for value in self._items]
        average = math.fsum(scaled) / count
        energy = math.fsum(value * value for value in scaled) / count
        return ErrorStats(count, maximum, maximum * average, maximum * math.sqrt(energy))


class StreamingErrorAccumulator:
    """Accumulate absolute errors in fixed memory, one observation at a time.

    Only scalar running state is retained, so the extra working set is
    independent of the total number of samples. Updates are value-at-a-time
    and chunk boundaries never alter the arithmetic, which guarantees
    identical statistics (and therefore identical pass verdicts) for every
    batch row cap. Compensated (Kahan) summation keeps the linear and
    squared-error sums accurate over long streams.
    """

    __slots__ = ("_count", "_maximum", "_sum", "_sum_compensation",
                 "_energy", "_energy_compensation")

    def __init__(self) -> None:
        self._count = 0
        self._maximum = 0.0
        self._sum = 0.0
        self._sum_compensation = 0.0
        self._energy = 0.0
        self._energy_compensation = 0.0

    @staticmethod
    def _compensated(total: float, compensation: float, term: float) -> tuple[float, float]:
        adjusted = term - compensation
        updated = total + adjusted
        compensation = (updated - total) - adjusted
        return updated, compensation

    def add(self, reference: Vector, candidate: Vector, location: str) -> None:
        if len(reference) != len(candidate):
            fail("width", location, "comparison vectors differ in width")
        for expected, actual in zip(reference, candidate, strict=True):
            delta = abs(expected - actual)
            if not math.isfinite(delta):
                fail("error-overflow", location, "absolute error cannot be represented")
            self._count += 1
            if delta > self._maximum:
                self._maximum = delta
            self._sum, self._sum_compensation = self._compensated(
                self._sum, self._sum_compensation, delta)
            self._energy, self._energy_compensation = self._compensated(
                self._energy, self._energy_compensation, delta * delta)

    @property
    def count(self) -> int:
        return self._count

    @property
    def maximum(self) -> float:
        return self._maximum

    def finish(self) -> ErrorStats:
        if not self._count:
            return ErrorStats(0, None, None, None)
        maximum = self._maximum
        if maximum == 0.0:
            return ErrorStats(self._count, 0.0, 0.0, 0.0)
        mean = self._sum / self._count
        root_mean_square = math.sqrt(max(0.0, self._energy / self._count))
        # Rounding can nudge an aggregate a single ULP past the exact bound;
        # the streamed values themselves can never exceed the measured max.
        if mean > maximum:
            mean = maximum
        if root_mean_square > maximum:
            root_mean_square = maximum
        if mean < 0.0:
            mean = 0.0
        if root_mean_square < 0.0:
            root_mean_square = 0.0
        return ErrorStats(self._count, maximum, mean, root_mean_square)
