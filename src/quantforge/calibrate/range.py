
"""Mergeable v1 range observations, including the empty state."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

from ..graph.contracts import fail, fields, finite, integer, member
from .weights import validate_quantile


@dataclass(frozen=True, slots=True)
class Range:
    count: int = 0
    low: float | None = None
    high: float | None = None
    zeros: int = 0
    #: When set, the symmetric endpoints are a weighted absolute quantile
    #: bound at this level rather than the observed min/max of raw values.
    quantile: float | None = None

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

    @classmethod
    def quantile_bound(cls, magnitude: float, *, count: int, zeros: int,
                       quantile: float) -> Range:
        """Build the symmetric ``[-magnitude, +magnitude]`` activation range."""
        level = validate_quantile(quantile, "range.quantile")
        endpoint = finite(magnitude, "range.quantile-magnitude")
        if endpoint < 0:
            fail("quantile", "range", "weighted quantile magnitude must be non-negative")
        if not math.isfinite(endpoint):
            fail("quantile", "range", "weighted quantile magnitude must be finite")
        bound = 0.0 if endpoint == 0 else endpoint
        return cls(count, -bound if bound > 0 else 0.0, bound, zeros, level)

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
        result: dict[str, Any] = {
            "count": self.count,
            "min": self.low,
            "max": self.high,
            "zeros": self.zeros,
        }
        if self.quantile is not None:
            result["quantile"] = self.quantile
        return result

    @classmethod
    def from_dict(cls, value: Any, location: str) -> Range:
        obj = fields(value, location, {"count", "min", "max", "zeros"}, {"quantile"})
        count = integer(obj["count"], member(location, "count"), minimum=0)
        zeros = integer(obj["zeros"], member(location, "zeros"), minimum=0, maximum=count)
        quantile = None
        if "quantile" in obj and obj["quantile"] is not None:
            quantile = validate_quantile(obj["quantile"], member(location, "quantile"))
        if count == 0:
            if obj["min"] is not None or obj["max"] is not None:
                fail("range", location, "empty range must have null endpoints")
            if quantile is not None:
                fail("range", location, "quantile range must contain observations")
            return cls()
        low = finite(obj["min"], member(location, "min"))
        high = finite(obj["max"], member(location, "max"))
        if low > high:
            fail("range", location, "minimum exceeds maximum")
        if quantile is not None:
            # Quantile bounds are symmetric activation limits derived from
            # weighted absolute values; the raw zero tally is informational
            # and the endpoints need not match every observed extreme.
            if low > 0.0 or high < 0.0:
                fail("range", location, "quantile activation bound must span zero")
            return cls(count, low, high, zeros, quantile)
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
