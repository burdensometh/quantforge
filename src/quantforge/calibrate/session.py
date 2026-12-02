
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
from .weights import DEFAULT_QUANTILE, EMPTY_WEIGHT_PREFIX, Weighting
from .weights import extend_weight_prefix, parse_weight, validate_quantile, weighted_abs_quantile

Commit = Callable[[Calibration], None]
ObserveHook = Callable[[str, Calibration, Sample], None]


class CalibrationSession:
    def __init__(self, graph: Graph, state: Calibration | None = None,
                 *, commit: Commit | None = None, quantile: float | None = None) -> None:
        if state is None:
            if quantile is not None:
                quantile = validate_quantile(quantile, "calibrate.quantile")
            state = Calibration.new(graph)
        else:
            state.check_graph(graph)
            if state.weighting is not None:
                # A resumed weighted checkpoint keeps its frozen level.
                quantile = state.weighting.quantile
            elif quantile is not None:
                quantile = validate_quantile(quantile, "calibrate.quantile")
        self.graph = graph
        self._state = state
        self._commit = commit
        self._quantile = quantile
        # Per-signal ``(absolute value, row weight)`` log for the current
        # session. It is seeded from a resumed weighted state so a checkpoint
        # suffix recomputes the quantile over the whole accepted prefix.
        self._history: dict[str, list[tuple[float, int]]] = {
            name: [] for name in graph.signal_names
        }
        if state.weighting is not None:
            for name, pairs in state.weighting.observations.items():
                if name in self._history:
                    self._history[name] = list(pairs)

    @property
    def state(self) -> Calibration:
        return self._state

    @property
    def quantile(self) -> float | None:
        return self._quantile

    def _replace(self, candidate: Calibration) -> Calibration:
        if self._commit is not None:
            self._commit(candidate)
        self._state = candidate
        return candidate

    def _resolve_weight(self, sample: Sample) -> int:
        if sample.weight is not None:
            return sample.weight
        # A weight-bearing stream treats rows without an explicit weight as
        # ordinary unit-weight observations.
        return 1

    def _observe_v1(self, sample: Sample, run_signals: MappingProxyType,
                   incoming: str, hook: ObserveHook | None) -> Calibration:
        previous = self._state
        current_abs = {
            name: [(abs(value), 1) for value in run_signals[name]]
            for name in self.graph.signal_names
        }
        signals = {
            name: previous.signals[name].merge(Range.observe(run_signals[name]))
            for name in self.graph.signal_names
        }
        candidate = replace(previous, samples=previous.samples + 1,
                            prefix=extend_prefix(previous.prefix, incoming),
                            signals=MappingProxyType(signals))
        if hook is not None:
            hook("before-sample-acceptance", candidate, sample)
        accepted = self._replace(candidate)
        for name, pairs in current_abs.items():
            self._history[name].extend(pairs)
        return accepted

    def _observe_weighted(self, sample: Sample, run_signals: MappingProxyType,
                          incoming: str, hook: ObserveHook | None, level: float) -> Calibration:
        previous = self._state
        resolved = self._resolve_weight(sample)
        names = self.graph.signal_names
        current_pairs = {
            name: tuple((abs(value), resolved) for value in run_signals[name])
            for name in names
        }
        all_pairs = {
            name: tuple(self._history[name]) + current_pairs[name]
            for name in names
        }
        signals: dict[str, Range] = {}
        observations: dict[str, tuple[tuple[float, int], ...]] = {}
        for name in names:
            pairs = all_pairs[name]
            observations[name] = pairs
            if any(weight > 0 for _, weight in pairs):
                magnitude = weighted_abs_quantile(pairs, level,
                                                  location=f"calibration.signals.{name}")
                zeros = sum(1 for value, _ in pairs if value == 0.0)
                signals[name] = Range.quantile_bound(
                    magnitude, count=len(pairs), zeros=zeros, quantile=level)
            else:
                # Every accepted row so far has weight zero: no effective
                # observation exists yet and compilation stays blocked.
                signals[name] = Range()
        if previous.weighting is not None:
            weight_prefix = extend_weight_prefix(previous.weighting.weight_prefix, resolved)
            total_weight = previous.weighting.total_weight + resolved
        else:
            # Weighted mode activates on this row; evidence for the earlier
            # ordinary rows is the unit-weight prefix.
            weight_prefix = EMPTY_WEIGHT_PREFIX
            for _ in range(previous.samples):
                weight_prefix = extend_weight_prefix(weight_prefix, 1)
            weight_prefix = extend_weight_prefix(weight_prefix, resolved)
            total_weight = previous.samples + resolved
        weighting = Weighting(
            quantile=level,
            total_weight=total_weight,
            rows=previous.samples + 1,
            weight_prefix=weight_prefix,
            observations=MappingProxyType(observations),
        )
        candidate = replace(previous, samples=previous.samples + 1,
                            prefix=extend_prefix(previous.prefix, incoming),
                            signals=MappingProxyType(signals),
                            weighting=weighting)
        if hook is not None:
            hook("before-sample-acceptance", candidate, sample)
        accepted = self._replace(candidate)
        for name in names:
            self._history[name].extend(current_pairs[name])
        return accepted

    def observe(self, sample: Sample, *, hook: ObserveHook | None = None) -> Calibration:
        previous = self._state
        if previous.frozen:
            fail("frozen", sample.location, "start a new session to observe more samples")
        # Validation also runs in Sample.__post_init__; this keeps direct
        # construction honest and never mutates state on a bad weight.
        if sample.weight is not None:
            parse_weight(sample.weight, f"{sample.location}.weight")
        run = evaluate(self.graph, sample.inputs)
        bound = {port.name: run.signals[port.name] for port in self.graph.inputs}
        incoming = sample_digest(sample.reference, bound, sample.weight)
        if previous.weighting is not None:
            level = previous.weighting.quantile
            return self._observe_weighted(sample, run.signals, incoming, hook, level)
        if self._quantile is not None:
            return self._observe_weighted(sample, run.signals, incoming, hook, self._quantile)
        if sample.weight is not None:
            return self._observe_weighted(sample, run.signals, incoming, hook, DEFAULT_QUANTILE)
        return self._observe_v1(sample, run.signals, incoming, hook)

    def observe_all(self, samples: Iterable[Sample], *,
                    hook: ObserveHook | None = None) -> Calibration:
        for sample in samples:
            self.observe(sample, hook=hook)
        return self.state

    def freeze(self) -> Calibration:
        if self.state.frozen:
            return self.state
        return self._replace(replace(self.state, status="frozen"))
