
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
from .scope import SupplementInfo, select_scope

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


def _read_count(value: Any, location: str) -> int:
    return integer(value, location, minimum=0)


@dataclass(frozen=True, slots=True)
class Calibration:
    graph_digest: str
    status: str
    samples: int
    prefix: str
    signals: Mapping[str, Range]
    weights: Mapping[str, WeightRanges]
    rows: Mapping[str, int] | None = None
    supplement: SupplementInfo | None = None

    @property
    def digest(self) -> str:
        return content_digest(self.to_dict())

    @property
    def frozen(self) -> bool:
        return self.status == "frozen"

    @property
    def totals(self) -> Mapping[str, int]:
        """Samples observed for each signal."""
        if self.rows is None:
            return MappingProxyType({name: self.samples for name in self.signals})
        return MappingProxyType(dict(self.rows))

    def sample_count(self, name: str, location: str = "calibration") -> int:
        try:
            return self.totals[name]
        except KeyError:
            fail("reference", location, f"unknown signal {name}")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "graph_digest": self.graph_digest,
            "status": self.status,
            "samples": self.samples,
            "prefix": self.prefix,
            "signals": {name: entry.to_dict() for name, entry in self.signals.items()},
            "weights": {name: entry.to_dict() for name, entry in self.weights.items()},
        }
        if self.rows is not None and self.supplement is not None:
            payload["rows"] = {name: count for name, count in self.rows.items()}
            payload["supplement"] = self.supplement.to_dict()
        return payload

    @classmethod
    def new(cls, graph: Graph) -> Calibration:
        signals = MappingProxyType({name: Range() for name in graph.signal_names})
        return cls(graph.digest, "collecting", 0, EMPTY_PREFIX, signals,
                   MappingProxyType(weight_ranges(graph)))

    @classmethod
    def from_dict(cls, value: Any, location: str = "calibration") -> Calibration:
        obj = fields(value, location, {"graph_digest", "status", "samples", "prefix",
                                       "signals", "weights"}, {"rows", "supplement"})
        graph_digest = digest_text(obj["graph_digest"], member(location, "graph_digest"))
        status = enum_text(obj["status"], member(location, "status"), STATES)
        samples = integer(obj["samples"], member(location, "samples"), minimum=0)
        prefix = digest_text(obj["prefix"], member(location, "prefix"))
        if (prefix == EMPTY_PREFIX) != (samples == 0):
            fail("prefix", location, "accepted-prefix evidence disagrees with sample count")
        signals = _read_map(obj["signals"], member(location, "signals"), Range.from_dict)
        weights = _read_map(obj["weights"], member(location, "weights"), WeightRanges.from_dict)
        rows = None
        supplement = None
        if "rows" in obj or "supplement" in obj:
            if "rows" not in obj or "supplement" not in obj:
                fail("missing", location, "supplemental statistics require rows and lineage")
            rows = _read_map(obj["rows"], member(location, "rows"), _read_count)
            supplement = SupplementInfo.from_dict(obj["supplement"], member(location, "supplement"))
            if set(rows) != set(signals):
                fail("coverage", member(location, "rows"),
                     "per-signal sample counts must cover every signal")
            for name in supplement.extended:
                if name not in rows:
                    fail("reference", member(location, "supplement"),
                         f"extended signal {name} is absent from the statistics")
        if not signals:
            fail("coverage", location, "statistics require at least one signal")
        if rows is None:
            if any(item.empty != (samples == 0) for item in signals.values()):
                fail("coverage", location, "signal emptiness disagrees with accepted sample count")
        elif any(item.empty != (total == 0) for item, total in
                 zip(signals.values(), (rows[name] for name in signals), strict=True)):
            fail("coverage", location, "signal emptiness disagrees with recorded sample counts")
        if any(total > samples for total in (rows or {}).values()):
            fail("coverage", member(location, "rows"),
                 "a signal cannot observe more rows than the accepted prefix")
        return cls(graph_digest, status, samples, prefix, signals, weights, rows, supplement)

    def check_graph(self, graph: Graph) -> None:
        if self.graph_digest != graph.digest:
            fail("graph-identity", "calibration", "statistics belong to a different graph")
        exact_keys(dict(self.signals), set(graph.widths), "calibration.signals")
        for name, expected_width in graph.widths.items():
            actual = self.signals[name].count
            expected_count = expected_width * self.sample_count(name, "calibration.signals")
            if actual != expected_count:
                fail("coverage", f"calibration.signals.{name}",
                     f"expected {expected_count} values, got {actual}")
        expected_weights = weight_ranges(graph)
        exact_keys(dict(self.weights), set(expected_weights), "calibration.weights")
        for name, expected in expected_weights.items():
            if self.weights[name] != expected:
                fail("weight-identity", f"calibration.weights.{name}",
                     "axis or coefficient coverage disagrees with source weights")
        if self.supplement is not None:
            scope = select_scope(graph, self.supplement.outputs)
            if self.supplement.extended != scope.extended:
                fail("scope", "calibration.supplement",
                     "recorded extension scope disagrees with source topology")
            if self.rows is not None:
                for name in self.supplement.extended:
                    if self.rows[name] != self.samples:
                        fail("coverage", "calibration.rows",
                             "extended signals must observe every accepted sample")
                retained = {self.rows[name] for name in self.signals
                            if name not in self.supplement.extended}
                if len(retained) > 1:
                    fail("coverage", "calibration.rows",
                         "signals excluded from the supplement disagree on their frozen count")

    def require_frozen(self, graph: Graph) -> None:
        self.check_graph(graph)
        if not self.frozen:
            fail("unfinished", "calibration", "freeze the statistics before compiling")
        if self.samples == 0:
            fail("empty-calibration", "calibration", "at least one accepted sample is required")
