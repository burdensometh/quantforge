"""Per-signal rounding classification and saturation-adjacent execution evidence.

The evidence records the *true* rounding events of an integer inference run:
every rounding primitive is fed the exact pre-rounding rational value
(``numerator / denominator`` of integer ratios derived from binary64 scales
and integer operands).  Each event is classified before rounding as one of:

* ``exact`` -- the ratio is an integer (the division is exact);
* ``tie_positive`` -- the ratio is exactly a positive half-integer;
* ``tie_negative`` -- the ratio is exactly a negative half-integer;
* ``fractional`` -- any other non-integer ratio.

Saturation is not a rounding class: the existing :class:`~quantforge.kernel.ops.Saturation`
counters stay separate and count only rounded codes strictly outside
``[-127, 127]``; a result landing exactly on either endpoint is not saturated.

Ratios are the share of each class among the rounding events that actually
occurred for that signal.  Inputs supplied as already-encoded int8 codes
(``codes=True``) perform no input rounding and therefore contribute no input
events; when a signal has zero rounding events every ratio is ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from collections.abc import Mapping as MappingABC
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from ..graph.contracts import exact_keys, fail, fields, identifier, integer, member
from ..quant import IntModel
from ..quant.numeric import (
    ROUND_EXACT,
    ROUND_FRACTIONAL,
    ROUND_TIE_NEGATIVE,
    ROUND_TIE_POSITIVE,
    ROUNDING_CLASSES,
    classify_rounding,
)

#: Canonical wire names for the four pre-rounding classes, in report order.
CATEGORY_KEYS: tuple[str, ...] = ROUNDING_CLASSES

#: Accepted alternative spellings when decoding evidence written by other
#: compatible producers.  The canonical writer always emits CATEGORY_KEYS.
_COUNT_ALIASES: dict[str, str] = {
    "roundings": "roundings",
    "total": "roundings",
    "events": "roundings",
    "rounding_count": "roundings",
    "rounding_events": "roundings",
    "event_count": "roundings",
    "exact": ROUND_EXACT,
    "integer": ROUND_EXACT,
    "integral": ROUND_EXACT,
    "divisible": ROUND_EXACT,
    "exact_division": ROUND_EXACT,
    "tie_positive": ROUND_TIE_POSITIVE,
    "positive_tie": ROUND_TIE_POSITIVE,
    "positive_ties": ROUND_TIE_POSITIVE,
    "ties_positive": ROUND_TIE_POSITIVE,
    "tie_up": ROUND_TIE_POSITIVE,
    "tie_negative": ROUND_TIE_NEGATIVE,
    "negative_tie": ROUND_TIE_NEGATIVE,
    "negative_ties": ROUND_TIE_NEGATIVE,
    "ties_negative": ROUND_TIE_NEGATIVE,
    "tie_down": ROUND_TIE_NEGATIVE,
    "fractional": ROUND_FRACTIONAL,
    "inexact": ROUND_FRACTIONAL,
    "other": ROUND_FRACTIONAL,
    "non_exact": ROUND_FRACTIONAL,
    "nonexact": ROUND_FRACTIONAL,
    "other_nonexact": ROUND_FRACTIONAL,
    "other_non_exact": ROUND_FRACTIONAL,
}
_RATIO_ALIASES = {
    "ratios": "ratios",
    "proportions": "ratios",
    "shares": "ratios",
    "fractions": "ratios",
}


@dataclass(frozen=True, slots=True)
class RoundingCounts:
    """Aggregate rounding events for one signal across a batch."""

    exact: int = 0
    tie_positive: int = 0
    tie_negative: int = 0
    fractional: int = 0

    @property
    def roundings(self) -> int:
        """Number of rounding events actually observed for this signal."""
        return self.exact + self.tie_positive + self.tie_negative + self.fractional

    #: Convenience alias for :attr:`roundings`.
    @property
    def total(self) -> int:
        return self.roundings

    def count_of(self, kind: str) -> int:
        if kind == ROUND_EXACT:
            return self.exact
        if kind == ROUND_TIE_POSITIVE:
            return self.tie_positive
        if kind == ROUND_TIE_NEGATIVE:
            return self.tie_negative
        if kind == ROUND_FRACTIONAL:
            return self.fractional
        fail("unsupported", "rounding-evidence", f"unknown rounding class {kind!r}")

    def record(self, kind: str) -> RoundingCounts:
        return replace(self, **{kind: self.count_of(kind) + 1})

    def merge(self, other: RoundingCounts) -> RoundingCounts:
        return RoundingCounts(
            self.exact + other.exact,
            self.tie_positive + other.tie_positive,
            self.tie_negative + other.tie_negative,
            self.fractional + other.fractional,
        )

    def ratio(self, kind: str) -> float | None:
        total = self.roundings
        if total == 0:
            return None
        return self.count_of(kind) / total

    def ratios(self) -> dict[str, float | None]:
        """Per-class share of actual rounding events; null when there are none."""
        return {kind: self.ratio(kind) for kind in CATEGORY_KEYS}

    # Common alternative spellings for the four counters.
    @property
    def positive_ties(self) -> int:
        return self.tie_positive

    @property
    def negative_ties(self) -> int:
        return self.tie_negative

    @property
    def tie_count(self) -> int:
        return self.tie_positive + self.tie_negative

    @property
    def other(self) -> int:
        return self.fractional

    @property
    def inexact(self) -> int:
        return self.fractional

    def to_dict(self) -> dict[str, Any]:
        return {
            "roundings": self.roundings,
            ROUND_EXACT: self.exact,
            ROUND_TIE_POSITIVE: self.tie_positive,
            ROUND_TIE_NEGATIVE: self.tie_negative,
            ROUND_FRACTIONAL: self.fractional,
            "ratios": self.ratios(),
        }

    @classmethod
    def from_dict(cls, value: Any, location: str) -> RoundingCounts:
        raw = value if isinstance(value, dict) else fail("type", location, "expected rounding counters")
        normalized: dict[str, Any] = {}
        for key, entry in raw.items():
            if key in _RATIO_ALIASES:
                target = _RATIO_ALIASES[key]
                if target in normalized:
                    fail("duplicate", location, f"conflicting ratio section {key}")
                normalized[target] = entry
                continue
            canonical = _COUNT_ALIASES.get(key)
            if canonical is None:
                fail("unknown", location, key)
            if canonical in normalized:
                fail("duplicate", location, f"conflicting counter key {key}")
            normalized[canonical] = entry
        obj = fields(normalized, location,
                     {"roundings", ROUND_EXACT, ROUND_TIE_POSITIVE, ROUND_TIE_NEGATIVE,
                      ROUND_FRACTIONAL},
                     optional={"ratios"})
        counts = cls(
            exact=integer(obj[ROUND_EXACT], member(location, ROUND_EXACT), minimum=0),
            tie_positive=integer(obj[ROUND_TIE_POSITIVE], member(location, ROUND_TIE_POSITIVE),
                                 minimum=0),
            tie_negative=integer(obj[ROUND_TIE_NEGATIVE], member(location, ROUND_TIE_NEGATIVE),
                                 minimum=0),
            fractional=integer(obj[ROUND_FRACTIONAL], member(location, ROUND_FRACTIONAL),
                               minimum=0),
        )
        declared_total = integer(obj["roundings"], member(location, "roundings"), minimum=0)
        if declared_total != counts.roundings:
            fail("coverage", location,
                 f"rounding total {declared_total} disagrees with class sum {counts.roundings}")
        if "ratios" not in obj or obj["ratios"] is None:
            # Ratios are derived from counts on every canonical write; an
            # omitted/null section is accepted and recomputed by to_dict().
            return counts
        ratios_path = member(location, "ratios")
        ratio_obj = fields(obj["ratios"], ratios_path, set(CATEGORY_KEYS))
        for kind in CATEGORY_KEYS:
            got = ratio_obj[kind]
            expected = counts.ratio(kind)
            ratio_location = member(ratios_path, kind)
            if expected is None:
                if got is not None:
                    fail("coverage", ratio_location, "ratio must be null when no rounding occurred")
                continue
            if type(got) not in (int, float) or isinstance(got, bool):
                fail("type", ratio_location, "expected a number or null")
            got_float = float(got)
            if not math.isfinite(got_float) or not 0.0 <= got_float <= 1.0:
                fail("bounds", ratio_location, "ratio must be a finite value in [0, 1]")
            if abs(got_float - expected) > 1e-12 * max(1.0, abs(expected)):
                fail("coverage", ratio_location,
                     f"ratio {got_float!r} disagrees with counts ({counts.count_of(kind)}/"
                     f"{counts.roundings}={expected!r})")
        return counts


@dataclass(frozen=True, slots=True)
class RoundingEvidence(MappingABC):
    """Ordered per-signal rounding classification totals for one execution."""

    signals: Mapping[str, RoundingCounts]

    def __getitem__(self, name: str) -> RoundingCounts:
        return self.signals[name]

    def __iter__(self):
        return iter(self.signals)

    def __len__(self) -> int:
        return len(self.signals)

    def to_dict(self) -> dict[str, Any]:
        return {name: counts.to_dict() for name, counts in self.signals.items()}

    @classmethod
    def from_dict(cls, value: Any, location: str = "rounding") -> RoundingEvidence:
        if not isinstance(value, dict):
            fail("type", location, "expected named per-signal rounding counters")
        signals: dict[str, RoundingCounts] = {}
        for name, entry in value.items():
            identifier(name, f"{location}.{name}")
            if name in signals:
                fail("duplicate", location, name)
            signals[name] = RoundingCounts.from_dict(entry, f"{location}.{name}")
        if not signals:
            fail("coverage", location, "rounding evidence requires at least one signal")
        return cls(MappingProxyType(signals))

    def check_model(self, model: IntModel, samples: int,
                    location: str = "execution.rounding") -> None:
        exact_keys(dict(self.signals), set(model.widths), location)
        for name, counts in self.signals.items():
            capacity = samples * model.widths[name]
            if counts.roundings > capacity:
                fail("coverage", f"{location}.{name}",
                     f"rounding count {counts.roundings} exceeds {capacity} {capacity}")
            if samples == 0 and counts.roundings != 0:
                fail("coverage", f"{location}.{name}", "empty batch must have no rounding events")

    def merge(self, other: RoundingEvidence) -> RoundingEvidence:
        names = tuple(self.signals) + tuple(name for name in other.signals
                                            if name not in self.signals)
        return RoundingEvidence(MappingProxyType(
            {name: self.signals.get(name, RoundingCounts()).merge(
                other.signals.get(name, RoundingCounts()))
             for name in names}))


class RoundingRecorder:
    """Mutable collector used while a single row is executed.

    The recorder is observation-only: recording an event never changes the
    code produced by the rounding primitive.
    """

    def __init__(self, names: Iterable[str]) -> None:
        self._counts: dict[str, RoundingCounts] = {name: RoundingCounts() for name in names}

    def record(self, signal: str, numerator: int, denominator: int) -> None:
        self._counts[signal] = self._counts[signal].record(
            classify_rounding(numerator, denominator))

    def record_kind(self, signal: str, kind: str) -> None:
        self._counts[signal] = self._counts[signal].record(kind)

    def counts(self, signal: str) -> RoundingCounts:
        return self._counts[signal]

    def snapshot(self) -> Mapping[str, RoundingCounts]:
        return MappingProxyType(dict(self._counts))

    def evidence(self) -> RoundingEvidence:
        return RoundingEvidence(MappingProxyType(dict(self._counts)))


def merge_row_rounding(rows: Iterable[Mapping[str, RoundingCounts]],
                       names: Iterable[str]) -> RoundingEvidence:
    """Merge per-row rounding maps into one batch evidence object."""
    merged = {name: RoundingCounts() for name in names}
    for row in rows:
        for name, counts in row.items():
            if name not in merged:
                fail("coverage", "rounding", f"unknown signal {name}")
            merged[name] = merged[name].merge(counts)
    return RoundingEvidence(MappingProxyType(merged))


def collect_rounding_evidence(model: IntModel, samples: Iterable[Any], *,
                              codes: bool = False) -> RoundingEvidence:
    """Run ``samples`` through ``model`` and return aggregated rounding evidence.

    ``codes=True`` treats every sample as pre-encoded int8 input vectors, so
    input signals contribute no rounding events.
    """
    from .executor import Runner  # local import to avoid the executor <-> evidence cycle

    batch = Runner(model).run_batch(samples, codes=codes, evidence=True)
    if batch.rounding is None:  # pragma: no cover - evidence=True always populates
        fail("evidence", "rounding", "runner did not collect rounding evidence")
    return batch.rounding


#: Short alias for callers that name the feature after the evidence report.
rounding_evidence = collect_rounding_evidence
