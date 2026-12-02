"""Rounding-event evidence API under the rounding-oriented module name.

The canonical implementation lives in :mod:`quantforge.kernel.evidence`;
this module re-exports it with a few descriptive aliases so callers can
import the rounding evidence surface by either name.
"""

from __future__ import annotations

from ..quant.numeric import (
    ROUND_EXACT,
    ROUND_FRACTIONAL,
    ROUND_TIE_NEGATIVE,
    ROUND_TIE_POSITIVE,
    ROUNDING_CLASSES,
    classify_fraction,
    classify_rounding,
)
from .evidence import (
    CATEGORY_KEYS,
    RoundingCounts,
    RoundingEvidence,
    RoundingRecorder,
    collect_rounding_evidence,
    merge_row_rounding,
    rounding_evidence,
)

# Descriptive aliases for the aggregate counter/report types.
RoundingStats = RoundingCounts
RoundingEventCounts = RoundingCounts
SignalRounding = RoundingCounts
RoundingReport = RoundingEvidence
RoundEvidence = RoundingEvidence
RoundingEventEvidence = RoundingEvidence

__all__ = [
    "CATEGORY_KEYS",
    "ROUND_EXACT",
    "ROUND_FRACTIONAL",
    "ROUND_TIE_NEGATIVE",
    "ROUND_TIE_POSITIVE",
    "ROUNDING_CLASSES",
    "RoundingCounts",
    "RoundingEventCounts",
    "RoundingEventEvidence",
    "RoundingEvidence",
    "RoundingRecorder",
    "RoundingReport",
    "RoundingStats",
    "RoundEvidence",
    "SignalRounding",
    "classify_fraction",
    "classify_rounding",
    "collect_rounding_evidence",
    "merge_row_rounding",
    "rounding_evidence",
]
