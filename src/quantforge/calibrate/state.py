
"""Single-graph v1 state and compatibility checks."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from ..graph.contracts import array, content_digest, digest_text, enum_text, exact_keys
from ..graph.contracts import fail, fields, identifier, integer, member
from ..graph.model import Graph
from .range import Range
from .samples import EMPTY_PREFIX

STATES = ("collecting", "frozen")


@dataclass(frozen=True, slots=True)
class WeightRanges:
    axis: int
    channels: tuple[Range, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"axis": self.axis, "channels": [entry.to_dict() for entry in self.channels]}

    @classmethod
    def from_dict(cls, value: Any, location: str) -> WeightRanges:
        obj = fields(value, location, {"axis", "channels"})
        axis = integer(obj["axis"], member(location, "axis"), minimum=0, maximum=1)
        channels = array(obj["channels"], member(location, "channels"), minimum=1)
        return cls(axis, tuple(
            Range.from_dict(item, member(member(location, "channels"), index))
            for index, item in enumerate(channels)
        ))


def weight_ranges(graph: Graph) -> dict[str, WeightRanges]:
    result = {}
    for node in graph.nodes:
        if node.weights is not None:
            result[node.name] = WeightRanges(
                node.weights.output_axis,
                tuple(Range.observe(channel) for channel in node.weights.channels()),
            )
    return result


def _read_map(value: Any, location: str, parse: Any) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        fail("type", location, "expected an object")
    return MappingProxyType({
        identifier(key, location): parse(entry, member(location, key))
        for key, entry in value.items()
    })


def _read_batches(value: Any, location: str) -> Mapping[str, str]:
    if not isinstance(value, dict):
        fail("type", location, "expected an object")
    return MappingProxyType({
        identifier(key, location): digest_text(entry, member(location, key))
        for key, entry in value.items()
    })


@dataclass(frozen=True, slots=True)
class Calibration:
    graph_digest: str
    status: str
    samples: int
    prefix: str
    signals: Mapping[str, Range]
    weights: Mapping[str, WeightRanges]
    batches: Mapping[str, str] = MappingProxyType({})

    @property
    def digest(self) -> str:
        return content_digest(self.to_dict())

    @property
    def frozen(self) -> bool:
        return self.status == "frozen"

    def to_dict(self) -> dict[str, Any]:
        document = {
            "graph_digest": self.graph_digest,
            "status": self.status,
            "samples": self.samples,
            "prefix": self.prefix,
            "signals": {name: entry.to_dict() for name, entry in self.signals.items()},
            "weights": {name: entry.to_dict() for name, entry in self.weights.items()},
        }
        if self.batches:
            document["batches"] = dict(self.batches)
        return document

    @classmethod
    def new(cls, graph: Graph) -> Calibration:
        signals = MappingProxyType({name: Range() for name in graph.signal_names})
        return cls(graph.digest, "collecting", 0, EMPTY_PREFIX, signals,
                   MappingProxyType(weight_ranges(graph)))

    @classmethod
    def from_dict(cls, value: Any, location: str = "calibration") -> Calibration:
        obj = fields(value, location, {"graph_digest", "status", "samples", "prefix",
                                       "signals", "weights"}, {"batches"})
        graph_digest = digest_text(obj["graph_digest"], member(location, "graph_digest"))
        status = enum_text(obj["status"], member(location, "status"), STATES)
        samples = integer(obj["samples"], member(location, "samples"), minimum=0)
        prefix = digest_text(obj["prefix"], member(location, "prefix"))
        if (prefix == EMPTY_PREFIX) != (samples == 0):
            fail("prefix", location, "accepted-prefix evidence disagrees with sample count")
        signals = _read_map(obj["signals"], member(location, "signals"), Range.from_dict)
        weights = _read_map(obj["weights"], member(location, "weights"), WeightRanges.from_dict)
        if not signals or any(item.empty != (samples == 0) for item in signals.values()):
            fail("coverage", location, "signal emptiness disagrees with accepted sample count")
        batches = _read_batches(obj.get("batches", {}), member(location, "batches"))
        if batches and samples == 0:
            fail("batch-ledger", location, "confirmed batches require accepted samples")
        return cls(graph_digest, status, samples, prefix, signals, weights, batches)

    def check_graph(self, graph: Graph) -> None:
        if self.graph_digest != graph.digest:
            fail("graph-identity", "calibration", "statistics belong to a different graph")
        exact_keys(dict(self.signals), set(graph.widths), "calibration.signals")
        for name, expected_width in graph.widths.items():
            actual = self.signals[name].count
            expected_count = expected_width * self.samples
            if actual != expected_count:
                fail("coverage", f"calibration.signals.{name}",
                     f"expected {expected_count} values, got {actual}")
        expected_weights = weight_ranges(graph)
        exact_keys(dict(self.weights), set(expected_weights), "calibration.weights")
        for name, expected in expected_weights.items():
            if self.weights[name] != expected:
                fail("weight-identity", f"calibration.weights.{name}",
                     "axis or coefficient coverage disagrees with source weights")

    def require_frozen(self, graph: Graph) -> None:
        self.check_graph(graph)
        if not self.frozen:
            fail("unfinished", "calibration", "freeze the statistics before compiling")
        if self.samples == 0:
            fail("empty-calibration", "calibration", "at least one accepted sample is required")
