"""Plan which cached calibration entries a new graph may reuse.

A v2 cache entry is reusable only when:

* the calibration data identity (ordered accepted-prefix digest and sample
  count) matches the feed being collected, and
* the signal's provenance digest in the new graph equals the provenance
  recorded with the entry.

Because a provenance digest folds in every input ancestor, the operator
contract and the Dense weights/layout, a changed producer automatically
invalidates its own signal and every downstream signal. Entries that fail
either condition must be re-observed. A v1 cache has no per-signal
identities, so nothing can be reused from it for a different graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from ..graph.execute import evaluate
from ..graph.model import Graph
from ..graph.provenance import provenance_map
from .range import Range
from .samples import EMPTY_PREFIX, extend_prefix, sample_digest
from .state import Calibration, SignalEntry, WeightRanges, weight_ranges


@dataclass(frozen=True, slots=True)
class ReusePlan:
    source_version: int
    same_graph: bool
    data_match: bool
    reusable_signals: tuple[str, ...]
    stale_signals: tuple[str, ...]
    reusable_weights: tuple[str, ...]
    stale_weights: tuple[str, ...]

    @property
    def reusable(self) -> bool:
        return bool(self.reusable_signals or self.reusable_weights)

    @property
    def fully_reusable(self) -> bool:
        return not self.stale_signals and not self.stale_weights

    def to_dict(self) -> dict[str, object]:
        return {
            "source_version": self.source_version,
            "same_graph": self.same_graph,
            "data_match": self.data_match,
            "reusable_signals": list(self.reusable_signals),
            "stale_signals": list(self.stale_signals),
            "reusable_weights": list(self.reusable_weights),
            "stale_weights": list(self.stale_weights),
        }


def feed_identity(graph: Graph, samples) -> tuple[str, int]:
    """Return the ordered-prefix digest and row count for a sample stream."""
    prefix = EMPTY_PREFIX
    count = 0
    for sample in samples:
        run = evaluate(graph, sample.inputs)
        bound = {port.name: run.signals[port.name] for port in graph.inputs}
        prefix = extend_prefix(prefix, sample_digest(sample.reference, bound))
        count += 1
    return prefix, count


def feed_identity_file(graph: Graph, path: str | Path) -> tuple[str, int]:
    from .samples import read_stream
    with Path(path).open("rb") as stream:
        return feed_identity(graph, read_stream(stream, str(path)))


def plan_reuse(graph: Graph, cache: Calibration, *, prefix: str, samples: int) -> ReusePlan:
    data_match = cache.prefix == prefix and cache.samples == samples and samples > 0
    same_graph = cache.graph_digest == graph.digest
    provenance = provenance_map(graph)
    reusable_signals: list[str] = []
    stale_signals: list[str] = []
    for name in graph.signal_names:
        entry = cache.entries.get(name)
        if (data_match and entry is not None and entry.provenance == provenance[name]
                and not entry.range.empty):
            reusable_signals.append(name)
        else:
            stale_signals.append(name)
    expected_weights = weight_ranges(graph)
    reusable_weights: list[str] = []
    stale_weights: list[str] = []
    for name, expected in expected_weights.items():
        stored = cache.weights.get(name)
        if data_match and stored is not None and stored.provenance == expected.provenance:
            reusable_weights.append(name)
        else:
            stale_weights.append(name)
    return ReusePlan(
        cache.version,
        same_graph,
        data_match,
        tuple(reusable_signals),
        tuple(stale_signals),
        tuple(reusable_weights),
        tuple(stale_weights),
    )


def retained_from_state(graph: Graph, state: Calibration) -> tuple[str, ...]:
    """Recover the retained-signal set from a persisted reuse checkpoint.

    A collecting checkpoint that already carries populated entries while
    its accepted sample count is below the full per-signal coverage must be
    a reuse checkpoint: those entries are retained evidence and must not be
    re-observed. Every provenance still recorded by the state is valid for
    the target graph by construction.
    """
    if state.samples == 0:
        return tuple(
            name for name in graph.signal_names
            if not state.entries[name].range.empty
        )
    full = graph.widths
    return tuple(
        name for name in graph.signal_names
        if state.entries[name].range.count > full[name] * state.samples
    )


def build_reused_state(graph: Graph, cache: Calibration, plan: ReusePlan) -> Calibration:
    """Construct a collecting state for ``graph`` from a reuse plan.

    Reusable entries keep their observed ranges and provenance verbatim.
    Every other signal starts from the empty range with the new graph's
    provenance, and changed Dense weights are recomputed from the source.

    The collecting state deliberately starts from zero accepted rows and
    the empty prefix even though retained entries already hold ranges:
    re-observing the feed rebuilds the sample count and ordered-prefix
    evidence, while retained ranges are left untouched. Freezing is only
    valid once re-observation restores full coverage, so a partial run can
    never reach the compiler.
    """
    provenance = provenance_map(graph)
    reusable = set(plan.reusable_signals)
    signals: dict[str, SignalEntry] = {}
    for name in graph.signal_names:
        if name in reusable:
            stored = cache.entries[name]
            signals[name] = SignalEntry(stored.range, provenance[name])
        else:
            signals[name] = SignalEntry(Range(), provenance[name])
    expected_weights = weight_ranges(graph)
    reusable_weights = set(plan.reusable_weights)
    weights: dict[str, WeightRanges] = {}
    for name, expected in expected_weights.items():
        if name in reusable_weights:
            stored = cache.weights[name]
            weights[name] = WeightRanges(expected.axis, stored.channels, expected.provenance)
        else:
            weights[name] = expected
    return Calibration(
        graph.digest,
        "collecting",
        0,
        EMPTY_PREFIX,
        MappingProxyType(signals),
        MappingProxyType(weights),
    )
