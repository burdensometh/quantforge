"""Selection scope for local recalibration of a frozen graph.

A supplement extends the statistics of one selected terminal output and
its exclusive ancestors.  An ancestor is exclusive when every consumer
of the signal lies inside the selected subgraph.  Graph inputs, shared
ancestors and signals on unselected branches keep their frozen ranges.
Changing a shared signal's activation scale would also change the
compiled unselected branch, so it must not move.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..graph.contracts import array, content_digest, digest_text, fail, fields
from ..graph.contracts import identifier, unique
from ..graph.model import Graph


@dataclass(frozen=True, slots=True)
class SupplementScope:
    outputs: tuple[str, ...]
    extended: tuple[str, ...]
    shared_inputs: tuple[str, ...]
    shared_ancestors: tuple[str, ...]
    unselected: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.outputs:
            fail("selection", "supplement.outputs", "select at least one declared output")
        if not self.extended:
            fail("selection", "supplement.extended", "the selection has nothing to extend")

    def to_dict(self) -> dict[str, Any]:
        return {
            "outputs": list(self.outputs),
            "extended": list(self.extended),
            "shared_inputs": list(self.shared_inputs),
            "shared_ancestors": list(self.shared_ancestors),
            "unselected": list(self.unselected),
        }


def select_scope(graph: Graph, outputs: tuple[str, ...]) -> SupplementScope:
    """Return which signals a local supplement may extend for ``outputs``."""
    unique(outputs, "supplement.outputs")
    if not outputs:
        fail("selection", "supplement.outputs", "select at least one declared output")
    for name in outputs:
        if name not in graph.outputs:
            fail("selection", "supplement.outputs", f"{name} is not a declared output")
    reachable = set(graph.ancestors(outputs))
    consumers = graph.consumers()
    inputs = tuple(port.name for port in graph.inputs)
    input_names = set(inputs)
    selected = set(outputs)
    extended = tuple(
        name for name in graph.signal_names
        if name in reachable
        and name not in input_names
        and (name in selected or all(child in reachable for child in consumers[name]))
    )
    shared = tuple(name for name in graph.signal_names
                   if name in reachable and name not in extended and name not in input_names)
    unselected = tuple(name for name in graph.signal_names if name not in reachable)
    shared_inputs = tuple(name for name in inputs if name in reachable)
    return SupplementScope(tuple(outputs), extended, shared_inputs, shared, unselected)


def topology_digest(graph: Graph) -> str:
    """Identity of endpoints and wiring, independent of weights and bias."""
    return content_digest({
        "inputs": [port.to_dict() for port in graph.inputs],
        "nodes": [
            {"id": node.name, "op": node.op, "inputs": list(node.inputs),
             "width": graph.widths[node.name]}
            for node in graph.nodes
        ],
        "outputs": list(graph.outputs),
    })


def weights_digest(graph: Graph) -> str:
    """Identity of every Dense coefficient table and bias."""
    return content_digest({
        node.name: {
            "layout": node.weights.layout,
            "rows": [list(row) for row in node.weights.rows],
            "bias": list(node.bias),
        }
        for node in graph.nodes if node.weights is not None
    })


@dataclass(frozen=True, slots=True)
class SupplementInfo:
    """Lineage recorded on a calibration produced by a local supplement."""

    base: str
    outputs: tuple[str, ...]
    extended: tuple[str, ...]
    topology: str
    weights: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "base": self.base,
            "outputs": list(self.outputs),
            "extended": list(self.extended),
            "topology": self.topology,
            "weights": self.weights,
        }

    @classmethod
    def from_dict(cls, value: Any, location: str) -> SupplementInfo:
        obj = fields(value, location, {"base", "outputs", "extended", "topology", "weights"})
        base = digest_text(obj["base"], f"{location}.base")
        topology = digest_text(obj["topology"], f"{location}.topology")
        weights = digest_text(obj["weights"], f"{location}.weights")
        outputs = tuple(identifier(item, f"{location}.outputs")
                        for item in array(obj["outputs"], f"{location}.outputs", minimum=1))
        extended = tuple(identifier(item, f"{location}.extended")
                         for item in array(obj["extended"], f"{location}.extended", minimum=1))
        unique(outputs, f"{location}.outputs")
        unique(extended, f"{location}.extended")
        if not set(outputs).issubset(extended):
            fail("scope", location, "selected outputs must be part of the extended signals")
        return cls(base, outputs, extended, topology, weights)

    @classmethod
    def for_graph(cls, graph: Graph, base_digest: str, scope: SupplementScope) -> SupplementInfo:
        return cls(base_digest, scope.outputs, scope.extended,
                   topology_digest(graph), weights_digest(graph))
