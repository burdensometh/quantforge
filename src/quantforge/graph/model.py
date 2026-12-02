
"""Validated v1 source graph and topology projections."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from types import MappingProxyType
from typing import Any, Mapping

from .contracts import array, content_digest, enum_text, fail, fields
from .contracts import identifier, integer, member, string, unique
from .tensor import DenseWeights, Vector, vector, width

OPS = ("dense", "relu", "add", "concat", "identity")
MAX_SIGNALS = 1024
MAX_FAN_IN = 64
MAX_INPUT_ORDERINGS = 40_320  # 8!


@dataclass(frozen=True, slots=True)
class Port:
    name: str
    width: int

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.name, "width": self.width}

    @classmethod
    def from_dict(cls, value: Any, location: str) -> Port:
        obj = fields(value, location, {"id", "width"})
        return cls(identifier(obj["id"], member(location, "id")),
                   width(obj["width"], member(location, "width")))


@dataclass(frozen=True, slots=True)
class Node:
    name: str
    op: str
    inputs: tuple[str, ...]
    weights: DenseWeights | None = None
    bias: Vector = ()

    def to_dict(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "id": self.name,
            "op": self.op,
            "inputs": list(self.inputs),
        }
        if self.weights is not None:
            document["weights"] = self.weights.to_dict()
            document["bias"] = list(self.bias)
        return document

    @classmethod
    def from_dict(cls, value: Any, location: str) -> Node:
        obj = fields(value, location, {"id", "op", "inputs"}, {"weights", "bias"})
        name = identifier(obj["id"], member(location, "id"))
        op = enum_text(obj["op"], member(location, "op"), OPS)
        refs = array(obj["inputs"], member(location, "inputs"), minimum=1)
        inputs = tuple(identifier(ref, member(member(location, "inputs"), i))
                       for i, ref in enumerate(refs))
        validate_arity(op, len(inputs), member(location, "inputs"))
        if op == "dense":
            if "weights" not in obj:
                fail("missing", location, "dense requires weights")
            weights = DenseWeights.from_dict(obj["weights"], member(location, "weights"))
            bias = vector(obj.get("bias", [0.0] * weights.output_width),
                          weights.output_width, member(location, "bias"))
            return cls(name, op, inputs, weights, bias)
        if "weights" in obj or "bias" in obj:
            fail("unknown", location, f"{op} does not accept weights or bias")
        return cls(name, op, inputs)


def validate_arity(op: str, count: int, location: str) -> None:
    if op in ("dense", "relu", "identity") and count != 1:
        fail("arity", location, f"{op} requires one input")
    if op == "add" and count != 2:
        fail("arity", location, "add requires two inputs")
    if op == "concat" and not 2 <= count <= MAX_FAN_IN:
        fail("arity", location, f"concat requires 2 to {MAX_FAN_IN} inputs")


def node_width(node: Node, sources: tuple[int, ...], location: str) -> int:
    if node.op == "dense":
        weights = node.weights
        assert weights is not None
        if weights.input_width != sources[0]:
            fail("shape", location, "dense input width disagrees with weight layout")
        return weights.output_width
    if node.op == "add" and sources[0] != sources[1]:
        fail("shape", location, "add inputs have different widths")
    if node.op == "concat":
        return width(sum(sources), location)
    return sources[0]


def topology(nodes: tuple[Node, ...], known: set[str]) -> tuple[Node, ...]:
    pending = {node.name: node for node in nodes}
    for node in nodes:
        for ref in node.inputs:
            if ref not in known and ref not in pending:
                fail("reference", f"graph.nodes.{node.name}", f"unknown input {ref}")
    ordered = []
    while pending:
        available = next((node for node in pending.values()
                          if all(ref in known for ref in node.inputs)), None)
        if available is None:
            fail("cycle", "graph.nodes", ", ".join(sorted(pending)))
        ordered.append(available)
        known.add(available.name)
        del pending[available.name]
    return tuple(ordered)


@dataclass(frozen=True, slots=True)
class Graph:
    name: str
    inputs: tuple[Port, ...]
    nodes: tuple[Node, ...]
    outputs: tuple[str, ...]
    widths: Mapping[str, int]
    digest: str

    @property
    def signal_names(self) -> tuple[str, ...]:
        return tuple(self.widths)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "name": self.name,
            "inputs": [port.to_dict() for port in self.inputs],
            "nodes": [node.to_dict() for node in self.nodes],
            "outputs": list(self.outputs),
        }

    def producers(self) -> Mapping[str, Node]:
        return MappingProxyType({node.name: node for node in self.nodes})

    def consumers(self) -> Mapping[str, tuple[str, ...]]:
        uses: dict[str, list[str]] = {signal: [] for signal in self.signal_names}
        for node in self.nodes:
            for input_name in dict.fromkeys(node.inputs):
                uses[input_name].append(node.name)
        return MappingProxyType({signal: tuple(children) for signal, children in uses.items()})

    def ancestors(self, names: tuple[str, ...]) -> tuple[str, ...]:
        seen = set()
        pending = list(names)
        producers = self.producers()
        while pending:
            signal = pending.pop()
            if signal not in self.widths:
                fail("reference", "graph.ancestors", signal)
            if signal not in seen:
                seen.add(signal)
                if signal in producers:
                    pending.extend(producers[signal].inputs)
        return tuple(signal for signal in self.signal_names if signal in seen)

    @classmethod
    def from_dict(cls, value: Any) -> Graph:
        obj = fields(value, "graph", {"version", "name", "inputs", "nodes", "outputs"})
        integer(obj["version"], "graph.version", minimum=1, maximum=1)
        name = string(obj["name"], "graph.name")
        raw_ports = array(obj["inputs"], "graph.inputs", minimum=1)
        raw_nodes = array(obj["nodes"], "graph.nodes")
        if len(raw_ports) + len(raw_nodes) > MAX_SIGNALS:
            fail("capacity", "graph", f"limit is {MAX_SIGNALS} signals")
        inputs = tuple(Port.from_dict(port, member("graph.inputs", pos))
                       for pos, port in enumerate(raw_ports))
        nodes = tuple(Node.from_dict(node, member("graph.nodes", pos))
                      for pos, node in enumerate(raw_nodes))
        unique(tuple(port.name for port in inputs) + tuple(node.name for node in nodes), "graph")
        widths = {port.name: port.width for port in inputs}
        nodes = topology(nodes, set(widths))
        for node in nodes:
            sources = tuple(widths[ref] for ref in node.inputs)
            widths[node.name] = node_width(node, sources, f"graph.nodes.{node.name}")
        raw_outputs = array(obj["outputs"], "graph.outputs", minimum=1)
        outputs = tuple(identifier(item, member("graph.outputs", pos))
                        for pos, item in enumerate(raw_outputs))
        unique(outputs, "graph.outputs")
        for output in outputs:
            if output not in widths:
                fail("reference", "graph.outputs", output)
        draft = cls(name, inputs, nodes, outputs, MappingProxyType(widths), "")
        return cls(name, inputs, nodes, outputs, draft.widths, content_digest(draft.to_dict()))

    def digest_with_input_order(self, ports: tuple[Port, ...]) -> str:
        """Digest this graph with a replacement ordered declaration of its inputs.

        Only the input declaration order changes. Every other contract value
        (port names and widths, nodes, outputs) is taken from this graph, so
        the result is provably a permutation of the same source document.
        """
        self._check_same_ports(ports)
        document = self.to_dict()
        document["inputs"] = [port.to_dict() for port in ports]
        return content_digest(document)

    def _check_same_ports(self, ports: tuple[Port, ...]) -> None:
        if {port.name for port in ports} != {port.name for port in self.inputs}:
            fail("input-ports", "graph.inputs", "reordered ports must keep the same names")
        if {port.name: port.width for port in ports} != {port.name: port.width
                                                         for port in self.inputs}:
            fail("input-ports", "graph.inputs", "reordered ports must keep the same widths")

    def with_reordered_inputs(self, digest: str) -> Graph | None:
        """Recover a graph equivalent to this one whose declared input order has `digest`.

        The name, widths, nodes and outputs are identical; only the order of
        the `inputs` array differs. Returns None when the stored identity does
        not correspond to any ordering of these same ports, or when the port
        count is too large to search exhaustively.
        """
        count = 1
        for index in range(2, len(self.inputs) + 1):
            count *= index
        if count > MAX_INPUT_ORDERINGS:
            return None
        document = self.to_dict()
        for order in permutations(range(len(self.inputs))):
            candidate = tuple(self.inputs[index] for index in order)
            document["inputs"] = [port.to_dict() for port in candidate]
            if content_digest(document) == digest:
                widths = {port.name: port.width for port in candidate}
                widths.update({node.name: self.widths[node.name] for node in self.nodes})
                return Graph(self.name, candidate, self.nodes, self.outputs,
                             MappingProxyType(widths), digest)
        return None


def reconcile_graph(source: Graph, stored_digest: str,
                    stored_inputs: tuple[Port, ...] | None = None,
                    *, location: str = "calibration") -> Graph:
    """Return the graph whose identity matches stored calibration evidence.

    A stored digest may have been produced by a source that declared the same
    input ports in a different order. Execution already binds inputs by name,
    so such a graph executes identically. The returned graph keeps the stored
    declaration order, which is what reports and compiled models must agree
    with. Any difference other than input declaration order is rejected.
    """
    if source.digest == stored_digest:
        return source
    recovered = source.with_reordered_inputs(stored_digest)
    if recovered is None:
        fail("graph-identity", location, "statistics belong to a different graph")
    if stored_inputs is not None and recovered.inputs != stored_inputs:
        fail("graph-identity", location, "stored input ports disagree with the graph")
    return recovered
