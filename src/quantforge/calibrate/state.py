
"""Versioned calibration state, compatibility checks and reuse matching.

Version 1 calibrations bind every observed range to one whole source graph
digest and can only be read back against that exact graph. Version 2 binds
each signal range and each Dense weight range to a provenance identity, so
individual entries can be reused by a different graph whenever the
calibration data identity and the signal's ancestors, weights, layout and
operator contract are all equivalent.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from ..graph.contracts import array, content_digest, digest_text, enum_text, exact_keys
from ..graph.contracts import fail, fields, identifier, integer, member
from ..graph.model import Graph
from ..graph.provenance import provenance_map, weight_provenance
from .range import Range
from .samples import EMPTY_PREFIX

STATES = ("collecting", "frozen")
CALIBRATION_VERSION = 2


@dataclass(frozen=True, slots=True)
class SignalEntry:
    range: Range
    provenance: str

    def to_dict(self) -> dict[str, Any]:
        document = self.range.to_dict()
        document["provenance"] = self.provenance
        return document

    @classmethod
    def from_dict(cls, value: Any, location: str) -> SignalEntry:
        obj = fields(value, location, {"count", "min", "max", "zeros", "provenance"})
        return cls(Range.from_dict(
            {key: obj[key] for key in ("count", "min", "max", "zeros")}, location),
                   digest_text(obj["provenance"], member(location, "provenance")))


@dataclass(frozen=True, slots=True)
class WeightRanges:
    axis: int
    channels: tuple[Range, ...]
    provenance: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "channels": [entry.to_dict() for entry in self.channels],
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, value: Any, location: str) -> WeightRanges:
        obj = fields(value, location, {"axis", "channels", "provenance"})
        axis = integer(obj["axis"], member(location, "axis"), minimum=0, maximum=1)
        channels = array(obj["channels"], member(location, "channels"), minimum=1)
        provenance = digest_text(obj["provenance"], member(location, "provenance"))
        return cls(axis, tuple(
            Range.from_dict(item, member(member(location, "channels"), index))
            for index, item in enumerate(channels)
        ), provenance)


def weight_ranges(graph: Graph) -> dict[str, WeightRanges]:
    provenance = provenance_map(graph)
    result = {}
    for node in graph.nodes:
        if node.weights is not None:
            result[node.name] = WeightRanges(
                node.weights.output_axis,
                tuple(Range.observe(channel) for channel in node.weights.channels()),
                weight_provenance(node, provenance),
            )
    return result


def _read_signal_map(value: Any, location: str) -> Mapping[str, SignalEntry]:
    if not isinstance(value, dict):
        fail("type", location, "expected an object")
    return MappingProxyType({
        identifier(key, location): SignalEntry.from_dict(
            entry, member(location, key))
        for key, entry in value.items()
    })


def _read_weight_map(value: Any, location: str) -> Mapping[str, WeightRanges]:
    if not isinstance(value, dict):
        fail("type", location, "expected an object")
    return MappingProxyType({
        identifier(key, location): WeightRanges.from_dict(
            entry, member(location, key))
        for key, entry in value.items()
    })


@dataclass(frozen=True, slots=True)
class Calibration:
    graph_digest: str
    status: str
    samples: int
    prefix: str
    entries: Mapping[str, SignalEntry]
    weights: Mapping[str, WeightRanges]
    version: int = CALIBRATION_VERSION

    @property
    def signals(self) -> Mapping[str, Range]:
        return MappingProxyType({name: entry.range for name, entry in self.entries.items()})

    @property
    def digest(self) -> str:
        return content_digest(self.to_dict())

    @property
    def frozen(self) -> bool:
        return self.status == "frozen"

    @property
    def ranges(self) -> Mapping[str, Range]:
        return self.signals

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_digest": self.graph_digest,
            "status": self.status,
            "samples": self.samples,
            "prefix": self.prefix,
            "signals": {name: entry.to_dict() for name, entry in self.entries.items()},
            "weights": {name: entry.to_dict() for name, entry in self.weights.items()},
        }

    @classmethod
    def new(cls, graph: Graph) -> Calibration:
        provenance = provenance_map(graph)
        signals = MappingProxyType({
            name: SignalEntry(Range(), provenance[name])
            for name in graph.signal_names
        })
        return cls(graph.digest, "collecting", 0, EMPTY_PREFIX, signals,
                   MappingProxyType(weight_ranges(graph)))

    @classmethod
    def from_dict(cls, value: Any, location: str = "calibration") -> Calibration:
        obj = fields(value, location, {"graph_digest", "status", "samples", "prefix",
                                       "signals", "weights"})
        graph_digest = digest_text(obj["graph_digest"], member(location, "graph_digest"))
        status = enum_text(obj["status"], member(location, "status"), STATES)
        samples = integer(obj["samples"], member(location, "samples"), minimum=0)
        prefix = digest_text(obj["prefix"], member(location, "prefix"))
        if (prefix == EMPTY_PREFIX) != (samples == 0):
            fail("prefix", location, "accepted-prefix evidence disagrees with sample count")
        entries = _read_signal_map(obj["signals"], member(location, "signals"))
        if not entries:
            fail("coverage", location, "at least one signal entry is required")
        # A v2 collecting checkpoint may retain populated entries (reused
        # evidence) before any new row is accepted. Only a populated state
        # must carry observations for every signal, and no state may mix a
        # populated sample count with an all-empty signal map.
        if samples > 0 and any(entry.range.empty for entry in entries.values()):
            fail("coverage", location, "signal emptiness disagrees with accepted sample count")
        weights = _read_weight_map(obj["weights"], member(location, "weights"))
        return cls(graph_digest, status, samples, prefix, entries, weights)

    @classmethod
    def from_v1_dict(cls, value: Any, graph: Graph,
                     location: str = "calibration") -> Calibration:
        """Upgrade a validated v1 payload into per-signal provenance entries."""
        obj = fields(value, location, {"graph_digest", "status", "samples", "prefix",
                                       "signals", "weights"})
        graph_digest = digest_text(obj["graph_digest"], member(location, "graph_digest"))
        if graph_digest != graph.digest:
            fail("graph-identity", location, "v1 statistics belong to a different graph")
        status = enum_text(obj["status"], member(location, "status"), STATES)
        samples = integer(obj["samples"], member(location, "samples"), minimum=0)
        prefix = digest_text(obj["prefix"], member(location, "prefix"))
        if (prefix == EMPTY_PREFIX) != (samples == 0):
            fail("prefix", location, "accepted-prefix evidence disagrees with sample count")
        provenance = provenance_map(graph)
        raw_signals = fields(obj["signals"], member(location, "signals"),
                             set(graph.widths))
        exact_keys(raw_signals, set(graph.widths), member(location, "signals"))
        signals = {}
        for name in graph.signal_names:
            observed = Range.from_dict(raw_signals[name],
                                       member(member(location, "signals"), name))
            if observed.empty != (samples == 0):
                fail("coverage", f"calibration.signals.{name}",
                     "signal emptiness disagrees with accepted sample count")
            signals[name] = SignalEntry(observed, provenance[name])
        raw_weights = fields(obj["weights"], member(location, "weights"),
                             {node.name for node in graph.nodes if node.weights is not None})
        expected_weights = weight_ranges(graph)
        exact_keys(raw_weights, set(expected_weights), member(location, "weights"))
        weights = {}
        for name, expected in expected_weights.items():
            legacy = fields(raw_weights[name], member(member(location, "weights"), name),
                            {"axis", "channels"})
            axis = integer(legacy["axis"],
                           member(member(member(location, "weights"), name), "axis"),
                           minimum=0, maximum=1)
            raw_channels = array(legacy["channels"],
                                 member(member(member(location, "weights"), name), "channels"),
                                 minimum=1)
            channels = tuple(
                Range.from_dict(item, member(member(member(location, "weights"), name), index))
                for index, item in enumerate(raw_channels)
            )
            if axis != expected.axis or channels != expected.channels:
                fail("weight-identity", f"calibration.weights.{name}",
                     "axis or coefficient coverage disagrees with source weights")
            weights[name] = WeightRanges(expected.axis, channels, expected.provenance)
        return cls(graph_digest, status, samples, prefix,
                   MappingProxyType(signals), MappingProxyType(weights))

    def check_graph(self, graph: Graph) -> None:
        """Strict whole-graph identity check used by same-graph workflows."""
        if self.graph_digest != graph.digest:
            fail("graph-identity", "calibration", "statistics belong to a different graph")
        exact_keys(dict(self.entries), set(graph.widths), "calibration.signals")
        provenance = provenance_map(graph)
        for name, expected_width in graph.widths.items():
            entry = self.entries[name]
            if entry.provenance != provenance[name]:
                fail("provenance", f"calibration.signals.{name}",
                     "cached signal identity disagrees with the source graph")
            actual = entry.range.count
            expected_count = expected_width * self.samples
            if actual != expected_count:
                fail("coverage", f"calibration.signals.{name}",
                     f"expected {expected_count} values, got {actual}")
        expected_weights = weight_ranges(graph)
        exact_keys(dict(self.weights), set(expected_weights), "calibration.weights")
        for name, expected in expected_weights.items():
            stored = self.weights[name]
            if stored.provenance != expected.provenance:
                fail("provenance", f"calibration.weights.{name}",
                     "cached weight identity disagrees with the source graph")
            if stored.axis != expected.axis or stored.channels != expected.channels:
                fail("weight-identity", f"calibration.weights.{name}",
                     "axis or coefficient coverage disagrees with source weights")

    def require_frozen(self, graph: Graph) -> None:
        self.check_graph(graph)
        if not self.frozen:
            fail("unfinished", "calibration", "freeze the statistics before compiling")
        self.check_frozen_coverage(graph)

    def check_frozen_coverage(self, graph: Graph) -> None:
        """Reject frozen partial caches before any compilation can consume them."""
        if self.samples == 0:
            fail("empty-calibration", "calibration", "at least one accepted sample is required")
        provenance = provenance_map(graph)
        for name in graph.signal_names:
            entry = self.entries.get(name)
            if entry is None or entry.provenance != provenance[name] or entry.range.empty:
                fail("coverage", f"calibration.signals.{name}",
                     "re-observe the changed signal and its downstream before compiling")
            expected_count = graph.widths[name] * self.samples
            if entry.range.count != expected_count:
                fail("coverage", f"calibration.signals.{name}",
                     f"expected {expected_count} values, got {entry.range.count}")
        expected_weights = weight_ranges(graph)
        for node in graph.nodes:
            if node.weights is None:
                continue
            stored = self.weights.get(node.name)
            expected = expected_weights[node.name]
            if stored is None or stored.provenance != expected.provenance:
                fail("coverage", f"calibration.weights.{node.name}",
                     "re-observe the changed Dense weights before compiling")
            if stored.axis != expected.axis or stored.channels != expected.channels:
                fail("weight-identity", f"calibration.weights.{node.name}",
                     "axis or coefficient coverage disagrees with source weights")
