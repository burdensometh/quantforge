
"""Mergeable v1 range observations, including the empty state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from ..graph.contracts import fail, fields, finite, integer, member


@dataclass(frozen=True, slots=True)
class Range:
    count: int = 0
    low: float | None = None
    high: float | None = None
    zeros: int = 0

    @classmethod
    def observe(cls, values: Iterable[float]) -> Range:
        iterator = iter(values)
        try:
            first = next(iterator)
        except StopIteration:
            return cls()
        count = 1
        zeros = int(first == 0)
        low = first
        high = first
        for value in iterator:
            low = min(low, value)
            high = max(high, value)
            zeros += int(value == 0)
            count += 1
        return cls(count, low, high, zeros)

    @property
    def empty(self) -> bool:
        return self.count == 0

    @property
    def magnitude(self) -> float | None:
        if self.low is None or self.high is None:
            return None
        return max(abs(self.low), abs(self.high))

    def merge(self, other: Range) -> Range:
        if self.empty:
            return other
        if other.empty:
            return self
        assert self.low is not None and self.high is not None
        assert other.low is not None and other.high is not None
        return Range(
            self.count + other.count,
            min(self.low, other.low),
            max(self.high, other.high),
            self.zeros + other.zeros,
        )

    def contains(self, value: float) -> bool:
        return self.low is not None and self.high is not None and self.low <= value <= self.high

    def to_dict(self) -> dict[str, Any]:
        return {"count": self.count, "min": self.low, "max": self.high, "zeros": self.zeros}

    @classmethod
    def from_dict(cls, value: Any, location: str) -> Range:
        obj = fields(value, location, {"count", "min", "max", "zeros"})
        count = integer(obj["count"], member(location, "count"), minimum=0)
        zeros = integer(obj["zeros"], member(location, "zeros"), minimum=0, maximum=count)
        if count == 0:
            if obj["min"] is not None or obj["max"] is not None:
                fail("range", location, "empty range must have null endpoints")
            return cls()
        low = finite(obj["min"], member(location, "min"))
        high = finite(obj["max"], member(location, "max"))
        if low > high:
            fail("range", location, "minimum exceeds maximum")
        if zeros and not low <= 0 <= high:
            fail("range", location, "zero observations contradict endpoints")
        if (low == 0 or high == 0) and zeros == 0:
            fail("range", location, "zero endpoint requires a zero observation")
        if low == high == 0 and zeros != count:
            fail("range", location, "all observations in a zero range must be zero")
        if zeros == count and (low != 0 or high != 0):
            fail("range", location, "all-zero count contradicts endpoints")
        if count == 1 and low != high:
            fail("range", location, "one observation must have equal endpoints")
        return cls(count, low, high, zeros)
