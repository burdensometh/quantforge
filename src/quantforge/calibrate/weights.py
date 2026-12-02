"""Non-negative integer sample weights and weighted absolute quantiles.

A weight is attached to a whole sample row. When a row has weight ``w``
every scalar observation of every layer produced by that row is counted
``w`` times in the weighted statistics; a weight of zero makes the row
contribute nothing.

The activation bound is the weighted absolute-value quantile at a
caller-given level ``q``: sort the absolute observations ascending and
take the first value whose cumulative weight reaches ``q * total_weight``.
The comparison mean and RMS use the same per-row weights through
:class:`quantforge.compare.metrics.ErrorBuffer`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from ..graph.contracts import content_digest, digest_text, fail, fields
from ..graph.contracts import finite, identifier, integer, member

WEIGHT_FIELD = "weight"

#: Chain genesis for the ordered weight evidence; mirrors EMPTY_PREFIX.
EMPTY_WEIGHT_PREFIX = content_digest({"sample-weights": 1})

#: Quantile level used when weighted rows are supplied without an explicit
#: level. Level 1 is the v1 extreme rule expressed as a weighted quantile:
#: the first cumulative weight reaching the whole total is the maximum.
DEFAULT_QUANTILE = 1.0


def parse_weight(value: Any, location: str) -> int:
    """Validate a row weight: a non-negative integer (booleans rejected)."""
    if type(value) is not int:
        fail("weight", location, "sample weight must be a non-negative integer")
    if value < 0:
        fail("weight", location, "sample weight must be non-negative")
    return value


def validate_quantile(value: Any, location: str) -> float:
    """Validate a quantile level expressed as a fraction in ``(0, 1]``."""
    if type(value) not in (int, float):
        fail("quantile", location, "expected a real number in (0, 1]")
    try:
        result = float(value)
    except OverflowError:
        fail("quantile", location, "quantile exceeds binary64 range")
    if not math.isfinite(result) or not (0.0 < result <= 1.0):
        fail("quantile", location, "quantile must be a finite number in (0, 1]")
    return result


def extend_weight_prefix(previous: str, weight: int) -> str:
    return content_digest([previous, weight])


def _cumulative_reaches(cumulative: int, total: int, quantile: float) -> bool:
    """Return ``cumulative >= quantile * total`` without float overflow."""
    try:
        return cumulative >= quantile * total
    except OverflowError:
        return Fraction(cumulative) >= Fraction(quantile) * total


def weighted_abs_quantile(pairs: Iterable[tuple[float, int]], quantile: float,
                          location: str = "weighted-quantile") -> float:
    """First absolute value whose cumulative weight reaches the quantile.

    ``pairs`` yields ``(absolute_value, row_weight)`` for every scalar
    observation. Pairs with non-positive weight are ignored, so zero-weight
    rows never influence the result. Cumulative weights are accumulated as
    exact integers; only the quantile cutoff uses the binary64 level.
    """
    level = validate_quantile(quantile, f"{location}.quantile")
    ordered = [
        (float(magnitude), int(weight))
        for magnitude, weight in pairs
        if type(weight) is int and weight > 0
    ]
    if not ordered:
        fail("empty-weights", location,
             "at least one observation with a positive sample weight is required")
    ordered.sort(key=lambda item: item[0])
    total = sum(weight for _, weight in ordered)
    cumulative = 0
    for magnitude, weight in ordered:
        cumulative += weight
        if _cumulative_reaches(cumulative, total, level):
            return magnitude
    return ordered[-1][0]


def weighted_quantile(values: Iterable[float], weights: Iterable[int], quantile: float,
                       location: str = "weighted-quantile") -> float:
    """Weighted absolute-value quantile over parallel ``values``/``weights``.

    ``values`` may be signed layer observations; their magnitudes determine
    the activation bound. ``weights`` holds one non-negative integer weight
    per value. This is the parallel-sequence form of
    :func:`weighted_abs_quantile`.
    """
    value_list = list(values)
    weight_list = list(weights)
    if len(value_list) != len(weight_list):
        fail("length", location, "values and weights must have the same length")
    pairs = []
    for index, (value, weight) in enumerate(zip(value_list, weight_list, strict=True)):
        parsed = parse_weight(weight, f"{location}.weights[{index}]")
        magnitude = abs(finite(value, f"{location}.values[{index}]"))
        pairs.append((magnitude, parsed))
    return weighted_abs_quantile(pairs, quantile, location)


@dataclass(frozen=True, slots=True)
class Weighting:
    """Frozen weight policy and ordered evidence for one calibration.

    ``observations`` retains the per-signal ``(absolute_value, row_weight)``
    log so that a checkpoint resumed from disk can recompute the quantile
    over the whole accepted prefix.
    """

    quantile: float
    total_weight: int
    rows: int
    weight_prefix: str
    observations: Mapping[str, tuple[tuple[float, int], ...]] = field(
        default_factory=lambda: MappingProxyType({}))

    @classmethod
    def start(cls, quantile: float) -> Weighting:
        level = validate_quantile(quantile, "calibration.weighting.quantile")
        return cls(level, 0, 0, EMPTY_WEIGHT_PREFIX, MappingProxyType({}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantile": self.quantile,
            "total_weight": self.total_weight,
            "rows": self.rows,
            "weight_prefix": self.weight_prefix,
            "observations": {
                name: [[magnitude, weight] for magnitude, weight in pairs]
                for name, pairs in self.observations.items()
            },
        }

    @classmethod
    def from_dict(cls, value: Any, location: str) -> Weighting:
        obj = fields(value, location,
                     {"quantile", "total_weight", "rows", "weight_prefix", "observations"})
        quantile = validate_quantile(obj["quantile"], member(location, "quantile"))
        total_weight = integer(obj["total_weight"], member(location, "total_weight"), minimum=0)
        rows = integer(obj["rows"], member(location, "rows"), minimum=0)
        weight_prefix = digest_text(obj["weight_prefix"], member(location, "weight_prefix"))
        raw_observations = obj["observations"]
        if not isinstance(raw_observations, dict):
            fail("type", member(location, "observations"), "expected an object")
        observations: dict[str, tuple[tuple[float, int], ...]] = {}
        observations_path = member(location, "observations")
        for name, raw_pairs in raw_observations.items():
            identifier(name, observations_path)
            pair_path = member(observations_path, name)
            if not isinstance(raw_pairs, list):
                fail("type", pair_path, "expected an array of [value, weight] pairs")
            pairs: list[tuple[float, int]] = []
            for index, pair in enumerate(raw_pairs):
                item_path = member(pair_path, index)
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    fail("type", item_path, "expected a [value, weight] pair")
                magnitude = finite(pair[0], member(item_path, 0))
                weight = integer(pair[1], member(item_path, 1), minimum=0)
                pairs.append((magnitude, weight))
            observations[name] = tuple(pairs)
        return cls(quantile, total_weight, rows, weight_prefix, MappingProxyType(observations))
