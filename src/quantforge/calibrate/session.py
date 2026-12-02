
"""Range observation with a clear per-row acceptance boundary."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Callable, Iterable

from ..graph.contracts import fail
from ..graph.execute import evaluate
from ..graph.model import Graph
from .range import Range
from .samples import Sample, extend_prefix, sample_digest
from .state import Calibration

Commit = Callable[[Calibration], None]
ObserveHook = Callable[[str, Calibration, Sample], None]


class CalibrationSession:
    def __init__(self, graph: Graph, state: Calibration | None = None,
                 *, commit: Commit | None = None) -> None:
        if state is None:
            state = Calibration.new(graph)
        else:
            state.check_graph(graph)
        self.graph = graph
        self._state = state
        self._commit = commit

    @property
    def state(self) -> Calibration:
        return self._state

    def _replace(self, candidate: Calibration) -> Calibration:
        if self._commit is not None:
            self._commit(candidate)
        self._state = candidate
        return candidate

    def observe(self, sample: Sample, *, hook: ObserveHook | None = None) -> Calibration:
        previous = self._state
        if previous.frozen:
            fail("frozen", sample.location, "start a new session to observe more samples")
        if previous.supplement is not None:
            return self._observe_supplement(previous, sample, hook)
        run = evaluate(self.graph, sample.inputs)
        bound = {port.name: run.signals[port.name] for port in self.graph.inputs}
        incoming = sample_digest(sample.reference, bound)
        signals = {
            name: previous.signals[name].merge(Range.observe(run.signals[name]))
            for name in self.graph.signal_names
        }
        candidate = replace(previous, samples=previous.samples + 1,
                            prefix=extend_prefix(previous.prefix, incoming),
                            signals=MappingProxyType(signals))
        if hook is not None:
            hook("before-sample-acceptance", candidate, sample)
        return self._replace(candidate)

    def _observe_supplement(self, previous: Calibration, sample: Sample,
                            hook: ObserveHook | None) -> Calibration:
        supplement = previous.supplement
        assert supplement is not None
        extended = supplement.extended
        run = evaluate(self.graph, sample.inputs)
        bound = {port.name: run.signals[port.name] for port in self.graph.inputs}
        incoming = sample_digest(sample.reference, bound)
        signals = {
            name: (previous.signals[name].merge(Range.observe(run.signals[name]))
                   if name in extended else previous.signals[name])
            for name in self.graph.signal_names
        }
        assert previous.rows is not None
        rows = {name: previous.rows[name] + (name in extended)
                for name in self.graph.signal_names}
        candidate = replace(previous, samples=previous.samples + 1,
                            prefix=extend_prefix(previous.prefix, incoming),
                            signals=MappingProxyType(signals),
                            rows=MappingProxyType(rows))
        if hook is not None:
            hook("before-sample-acceptance", candidate, sample)
        return self._replace(candidate)

    def observe_all(self, samples: Iterable[Sample], *,
                    hook: ObserveHook | None = None) -> Calibration:
        for sample in samples:
            self.observe(sample, hook=hook)
        return self.state

    def freeze(self) -> Calibration:
        if self.state.frozen:
            return self.state
        return self._replace(replace(self.state, status="frozen"))
