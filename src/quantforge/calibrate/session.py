
"""Range observation with a clear per-row acceptance boundary."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Callable, Iterable

from ..graph.contracts import fail
from ..graph.execute import evaluate
from ..graph.model import Graph
from ..graph.provenance import provenance_map
from .range import Range
from .reuse import ReusePlan
from .samples import Sample, extend_prefix, sample_digest
from .state import Calibration, SignalEntry

Commit = Callable[[Calibration], None]
ObserveHook = Callable[[str, Calibration, Sample], None]


class CalibrationSession:
    def __init__(self, graph: Graph, state: Calibration | None = None,
                 *, commit: Commit | None = None, plan: ReusePlan | None = None,
                 partial: bool = False) -> None:
        if state is None:
            state = Calibration.new(graph)
        elif plan is None and not partial:
            state.check_graph(graph)
        elif plan is not None and not partial:
            self._validate_reuse_state(graph, state, plan)
        else:
            self._validate_partial_state(graph, state)
        self.graph = graph
        self._state = state
        self._commit = commit
        self._retained = () if plan is None else plan.reusable_signals
        self.plan = plan
        self._provenance = provenance_map(graph)

    @staticmethod
    def _validate_partial_state(graph: Graph, state: Calibration) -> None:
        if state.frozen:
            fail("unfinished", "calibration", "a reused cache must re-enter the collecting state")
        provenance = provenance_map(graph)
        for name in graph.signal_names:
            entry = state.entries[name]
            if entry.provenance != provenance[name]:
                fail("provenance", f"calibration.signals.{name}",
                     "reuse state provenance disagrees with the source graph")

    @staticmethod
    def _validate_reuse_state(graph: Graph, state: Calibration,
                              plan: ReusePlan | None) -> None:
        if state.frozen:
            fail("unfinished", "calibration", "a reused cache must re-enter the collecting state")
        provenance = provenance_map(graph)
        retained = set() if plan is None else set(plan.reusable_signals)
        for name in graph.signal_names:
            entry = state.entries[name]
            if entry.provenance != provenance[name]:
                fail("provenance", f"calibration.signals.{name}",
                     "reuse state provenance disagrees with the source graph")
            if plan is None:
                continue
            if name in retained and entry.range.empty:
                fail("coverage", f"calibration.signals.{name}",
                     "reused signal carries no observed range")
            if name not in retained and not entry.range.empty:
                fail("coverage", f"calibration.signals.{name}",
                     "stale signal must start from an empty range")

    @property
    def state(self) -> Calibration:
        return self._state

    @property
    def retained_signals(self) -> tuple[str, ...]:
        return self._retained

    def _replace(self, candidate: Calibration) -> Calibration:
        if self._commit is not None:
            self._commit(candidate)
        self._state = candidate
        return candidate

    def observe(self, sample: Sample, *, hook: ObserveHook | None = None) -> Calibration:
        previous = self._state
        if previous.frozen:
            fail("frozen", sample.location, "start a new session to observe more samples")
        run = evaluate(self.graph, sample.inputs)
        bound = {port.name: run.signals[port.name] for port in self.graph.inputs}
        incoming = sample_digest(sample.reference, bound)
        retained = set(self._retained)
        signals = {}
        for name in self.graph.signal_names:
            if name in retained:
                signals[name] = previous.entries[name]
            else:
                observed = Range.observe(run.signals[name])
                signals[name] = SignalEntry(
                    previous.entries[name].range.merge(observed),
                    self._provenance[name],
                )
        candidate = replace(previous, samples=previous.samples + 1,
                            prefix=extend_prefix(previous.prefix, incoming),
                            entries=MappingProxyType(signals))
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
        candidate = replace(self.state, status="frozen")
        if candidate.samples:
            candidate.check_frozen_coverage(self.graph)
        return self._replace(candidate)
