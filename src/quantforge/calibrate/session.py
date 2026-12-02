
"""Range observation with a clear per-row and per-batch acceptance boundary."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Callable, Iterable

from ..graph.contracts import fail, identifier
from ..graph.execute import evaluate
from ..graph.model import Graph
from .range import Range
from .samples import Sample, batch_digest, extend_prefix, sample_digest
from .state import Calibration

Commit = Callable[[Calibration], None]
ObserveHook = Callable[[str, Calibration, Sample], None]


@dataclass(frozen=True, slots=True)
class BatchReceipt:
    batch_id: str
    digest: str
    samples: int
    status: str

    def to_dict(self) -> dict[str, str | int]:
        return {
            "batch_id": self.batch_id,
            "digest": self.digest,
            "samples": self.samples,
            "status": self.status,
        }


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

    def observe_all(self, samples: Iterable[Sample], *,
                    hook: ObserveHook | None = None) -> Calibration:
        for sample in samples:
            self.observe(sample, hook=hook)
        return self.state

    def observe_batch(self, batch_id: str, samples: Iterable[Sample], *,
                      hook: ObserveHook | None = None) -> BatchReceipt:
        """Atomically confirm one caller-identified batch of samples.

        Re-sending the same batch identifier with the same ordered samples is
        idempotent: it contributes nothing again and returns a duplicate
        receipt. The same identifier with different content raises a conflict
        without changing any accepted statistics.
        """
        identifier(batch_id, "batch.id")
        rows = tuple(samples)
        if not rows:
            fail("batch-empty", f"batch:{batch_id}", "a confirmed batch needs at least one sample")
        previous = self._state
        if previous.frozen:
            fail("frozen", f"batch:{batch_id}",
                 "start a new session to observe more samples")

        staged = previous
        incoming_digests: list[str] = []
        for sample in rows:
            run = evaluate(self.graph, sample.inputs)
            bound = {port.name: run.signals[port.name] for port in self.graph.inputs}
            incoming = sample_digest(sample.reference, bound)
            incoming_digests.append(incoming)
            signals = {
                name: staged.signals[name].merge(Range.observe(run.signals[name]))
                for name in self.graph.signal_names
            }
            staged = replace(staged, samples=staged.samples + 1,
                             prefix=extend_prefix(staged.prefix, incoming),
                             signals=MappingProxyType(signals))
            if hook is not None:
                hook("before-batch-acceptance", staged, sample)

        fingerprint = batch_digest(incoming_digests)
        location = f"batch:{batch_id}"
        known = previous.batches.get(batch_id)
        if known is not None:
            if known != fingerprint:
                fail("batch-conflict", location,
                     "batch identifier was already confirmed with different samples")
            return BatchReceipt(batch_id, fingerprint, len(rows), "duplicate")

        ledger = dict(previous.batches)
        ledger[batch_id] = fingerprint
        candidate = replace(staged, batches=MappingProxyType(ledger))
        self._replace(candidate)
        return BatchReceipt(batch_id, fingerprint, len(rows), "accepted")

    def freeze(self) -> Calibration:
        if self.state.frozen:
            return self.state
        return self._replace(replace(self.state, status="frozen"))
