
"""Check how a sample set covers the ranges of a frozen calibration.

Coverage uses the floating observer. Its directional counts describe
values outside observed bounds, which are generally different from the
integer runner's saturation counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from ..graph.contracts import fail, unique
from ..graph.execute import evaluate
from ..graph.model import Graph
from ..graph.tensor import Vector
from .range import Range
from .samples import EMPTY_PREFIX, Sample, extend_prefix, sample_digest
from .state import Calibration


@dataclass(frozen=True, slots=True)
class Witness:
    sample_ordinal: int
    sample_reference: str | None
    channel: int
    value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_ordinal": self.sample_ordinal,
            "sample_reference": self.sample_reference,
            "channel": self.channel,
            "value": self.value,
        }


@dataclass(frozen=True, slots=True)
class RangeStatus:
    name: str
    reference: Range
    evaluated: Range
    below: int
    above: int
    first_below: Witness | None
    first_above: Witness | None

    @property
    def assessed(self) -> bool:
        return not self.reference.empty and not self.evaluated.empty

    @property
    def outside(self) -> int:
        return self.below + self.above

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.name,
            "reference": self.reference.to_dict(),
            "evaluated": self.evaluated.to_dict(),
            "assessed": self.assessed,
            "below": self.below,
            "above": self.above,
            "first_below": None if self.first_below is None else self.first_below.to_dict(),
            "first_above": None if self.first_above is None else self.first_above.to_dict(),
        }


class _RangeProbe:
    def __init__(self, reference: Range) -> None:
        self.reference = reference
        self.evaluated = Range()
        self.below = 0
        self.above = 0
        self.first_below: Witness | None = None
        self.first_above: Witness | None = None

    def enter(self, values: Vector, ordinal: int, sample: Sample) -> None:
        self.evaluated = self.evaluated.merge(Range.observe(values))
        low = self.reference.low
        high = self.reference.high
        if low is None or high is None:
            return
        for index, value in enumerate(values):
            if value < low:
                self.below += 1
                if self.first_below is None:
                    self.first_below = Witness(ordinal, sample.reference, index, value)
            elif value > high:
                self.above += 1
                if self.first_above is None:
                    self.first_above = Witness(ordinal, sample.reference, index, value)

    def finish(self, name: str) -> RangeStatus:
        return RangeStatus(name, self.reference, self.evaluated, self.below, self.above,
                           self.first_below, self.first_above)


@dataclass(frozen=True, slots=True)
class RangeReview:
    graph_digest: str
    calibration_digest: str
    evaluated_samples: int
    evaluated_prefix: str
    stored_samples: int
    matched_prefix: bool
    signals: tuple[RangeStatus, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_digest": self.graph_digest,
            "calibration_digest": self.calibration_digest,
            "evaluated_samples": self.evaluated_samples,
            "evaluated_prefix": self.evaluated_prefix,
            "stored_samples": self.stored_samples,
            "matched_prefix": self.matched_prefix,
            "signal_values_outside": sum(item.outside for item in self.signals),
            "signals": [item.to_dict() for item in self.signals],
        }


def review_ranges(graph: Graph, calibration: Calibration, rows: Iterable[Sample], *,
                  signals: tuple[str, ...] | None = None) -> RangeReview:
    calibration.check_graph(graph)
    if not calibration.frozen:
        fail("unfinished", "range-review", "freeze calibration before checking coverage")
    names = graph.signal_names if signals is None else signals
    unique(names, "range-review.signals")
    if not names:
        fail("selection", "range-review.signals", "select at least one signal")
    probes = {}
    for name in names:
        if name not in calibration.signals:
            fail("selection", "range-review.signals", f"unknown signal {name}")
        probes[name] = _RangeProbe(calibration.signals[name])
    prefix = EMPTY_PREFIX
    samples = 0
    for ordinal, sample in enumerate(rows, 1):
        evaluated = evaluate(graph, sample.inputs,
                             dense_rounding=calibration.dense_rounding)
        inputs = {port.name: evaluated.signals[port.name] for port in graph.inputs}
        prefix = extend_prefix(prefix, sample_digest(sample.reference, inputs))
        for name, probe in probes.items():
            probe.enter(evaluated.signals[name], ordinal, sample)
        samples += 1
    matched = samples == calibration.samples and prefix == calibration.prefix
    return RangeReview(graph.digest, calibration.digest, samples, prefix, calibration.samples,
                       matched, tuple(probe.finish(name) for name, probe in probes.items()))
