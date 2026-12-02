
"""Measure the effect of recalibrating one source graph."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

from ..calibrate import Sample
from ..graph.contracts import fail, unique
from ..graph.model import Graph
from ..kernel import Runner, Saturation
from ..quant import IntModel
from .analyze import bind_graph, check_pair
from .metrics import ErrorBuffer, ErrorStats
from .reference import float_reference


@dataclass(frozen=True, slots=True)
class Change:
    ordinal: int
    reference: str | None
    channel: int
    expected: float
    previous: float
    candidate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample": self.ordinal,
            "id": self.reference,
            "channel": self.channel,
            "float": self.expected,
            "previous": self.previous,
            "candidate": self.candidate,
        }


@dataclass(frozen=True, slots=True)
class ChangeSummary:
    signal: str
    previous_error: ErrorStats
    candidate_error: ErrorStats
    previous_saturation: Saturation
    candidate_saturation: Saturation
    improved: int
    worsened: int
    equal: int
    first_regression: Change | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "previous_error": self.previous_error.to_dict(),
            "candidate_error": self.candidate_error.to_dict(),
            "previous_saturation": self.previous_saturation.to_dict(),
            "candidate_saturation": self.candidate_saturation.to_dict(),
            "improved_values": self.improved,
            "worsened_values": self.worsened,
            "equal_values": self.equal,
            "first_regression": None if self.first_regression is None else self.first_regression.to_dict(),
        }


class _Comparison:
    def __init__(self) -> None:
        self.previous = ErrorBuffer()
        self.candidate = ErrorBuffer()
        self.previous_clips = Saturation()
        self.candidate_clips = Saturation()
        self.improved = 0
        self.worsened = 0
        self.equal = 0
        self.first_regression: Change | None = None

    def observe(self, name: str, ordinal: int, sample: Sample,
                reference: tuple[float, ...], old: tuple[float, ...], new: tuple[float, ...],
                previous_saturation: Saturation, candidate_saturation: Saturation) -> None:
        self.previous.add(reference, old, f"regression.{name}.previous")
        self.candidate.add(reference, new, f"regression.{name}.candidate")
        self.previous_clips = self.previous_clips.merge(previous_saturation)
        self.candidate_clips = self.candidate_clips.merge(candidate_saturation)
        for index, (expected, left, right) in enumerate(zip(reference, old, new, strict=True)):
            old_error = math.fabs(expected - left)
            new_error = math.fabs(expected - right)
            if new_error > old_error:
                self.worsened += 1
                if self.first_regression is None:
                    self.first_regression = Change(ordinal, sample.reference, index, expected, left, right)
            elif new_error < old_error:
                self.improved += 1
            else:
                self.equal += 1

    def finish(self, name: str) -> ChangeSummary:
        return ChangeSummary(name, self.previous.finish(), self.candidate.finish(),
                             self.previous_clips, self.candidate_clips, self.improved,
                             self.worsened, self.equal, self.first_regression)


@dataclass(frozen=True, slots=True)
class Regression:
    graph_digest: str
    previous_model: str
    candidate_model: str
    samples: int
    signals: tuple[ChangeSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_digest": self.graph_digest,
            "previous_model": self.previous_model,
            "candidate_model": self.candidate_model,
            "samples": self.samples,
            "signals": [signal.to_dict() for signal in self.signals],
        }


def assess_recalibration(graph: Graph, previous: IntModel, candidate: IntModel,
                         samples: Iterable[Sample], *,
                         signals: tuple[str, ...] | None = None) -> Regression:
    check_pair(graph, previous)
    check_pair(graph, candidate)
    # Both models share one stored identity; evaluate the source in that order.
    graph = bind_graph(graph, previous)
    names = graph.outputs if signals is None else signals
    unique(names, "regression.signals")
    if not names:
        fail("selection", "regression.signals", "select at least one signal")
    probes = {}
    for name in names:
        if name not in graph.widths:
            fail("selection", "regression.signals", f"unknown signal {name}")
        probes[name] = _Comparison()
    first = Runner(previous)
    second = Runner(candidate)
    count = 0
    for ordinal, sample in enumerate(samples, 1):
        expected = float_reference(graph, sample.inputs)
        older = first.run(sample.inputs, trace=True)
        newer = second.run(sample.inputs, trace=True)
        assert older.trace is not None and newer.trace is not None
        for name, probe in probes.items():
            previous_scale = previous.scales[name]
            candidate_scale = candidate.scales[name]
            old = tuple(code * previous_scale for code in older.trace[name])
            new = tuple(code * candidate_scale for code in newer.trace[name])
            probe.observe(name, ordinal, sample, expected[name], old, new, older.saturation[name],
                          newer.saturation[name])
        count += 1
    result = tuple(probe.finish(name) for name, probe in probes.items())
    return Regression(graph.digest, previous.digest, candidate.digest, count, result)
