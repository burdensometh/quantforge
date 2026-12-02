
"""The executable v1 integer graph, independent of the source weights."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from ..graph.contracts import array, content_digest, digest_text, enum_text, fail
from ..graph.contracts import exact_keys, fields, identifier, integer, member, string, unique
from ..graph.model import MAX_SIGNALS, OPS, Port, validate_arity
from ..graph.tensor import IntVector, MAX_WEIGHT_ELEMENTS, Vector, vector, width
from .numeric import BIAS_MAX, BIAS_MIN, QMAX, QMIN, ROUNDING, SCHEME, scale_value


@dataclass(frozen=True, slots=True)
class FallbackParameters:
    """Original source weights used when one Dense layer runs in floating point."""

    weights: tuple[Vector, ...]
    bias: Vector

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": [list(row) for row in self.weights],
            "bias": list(self.bias),
        }

    @classmethod
    def from_dict(cls, value: Any, location: str, input_width: int,
                  output_width: int) -> FallbackParameters:
        obj = fields(value, location, {"weights", "bias"})
        if input_width * output_width > MAX_WEIGHT_ELEMENTS:
            fail("capacity", location, "fallback coefficient table exceeds limit")
        weight_path = member(location, "weights")
        raw_weights = array(obj["weights"], weight_path, length=output_width)
        weights = tuple(vector(row, input_width, member(weight_path, idx))
                        for idx, row in enumerate(raw_weights))
        bias = vector(obj["bias"], output_width, member(location, "bias"))
        return cls(weights, bias)


@dataclass(frozen=True, slots=True)
class DenseParameters:
    source_axis: int
    weight_scales: tuple[float, ...]
    weights: tuple[IntVector, ...]
    bias: IntVector
    fallback: FallbackParameters | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "source_axis": self.source_axis,
            "weight_scales": list(self.weight_scales),
            "weights": [list(row) for row in self.weights],
            "bias": list(self.bias),
        }
        if self.fallback is not None:
            result["fallback"] = self.fallback.to_dict()
        return result

    @classmethod
    def from_dict(cls, value: Any, location: str, input_width: int,
                  output_width: int) -> DenseParameters:
        obj = fields(value, location, {"source_axis", "weight_scales", "weights", "bias"},
                     {"fallback"})
        axis = integer(obj["source_axis"], member(location, "source_axis"), minimum=0, maximum=1)
        if input_width * output_width > MAX_WEIGHT_ELEMENTS:
            fail("capacity", location, "dense coefficient table exceeds limit")
        scale_path = member(location, "weight_scales")
        raw_scales = array(obj["weight_scales"], scale_path, length=output_width)
        scales = tuple(scale_value(entry, member(scale_path, idx))
                       for idx, entry in enumerate(raw_scales))
        weight_path = member(location, "weights")
        raw_weights = array(obj["weights"], weight_path, length=output_width)
        weights = tuple(
            read_codes(row, member(weight_path, idx), input_width, QMIN, QMAX)
            for idx, row in enumerate(raw_weights)
        )
        bias = read_codes(obj["bias"], member(location, "bias"), output_width, BIAS_MIN, BIAS_MAX)
        fallback = None
        if "fallback" in obj:
            fallback = FallbackParameters.from_dict(
                obj["fallback"], member(location, "fallback"), input_width, output_width)
        return cls(axis, scales, weights, bias, fallback)


def read_codes(value: Any, location: str, size: int, low: int, high: int) -> IntVector:
    raw = array(value, location, length=size)
    return tuple(integer(entry, member(location, index), minimum=low, maximum=high)
                 for index, entry in enumerate(raw))


@dataclass(frozen=True, slots=True)
class IntNode:
    name: str
    op: str
    inputs: tuple[str, ...]
    width: int
    dense: DenseParameters | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "id": self.name,
            "op": self.op,
            "inputs": list(self.inputs),
            "width": self.width,
        }
        if self.dense is not None:
            result["dense"] = self.dense.to_dict()
        return result

    @classmethod
    def from_dict(cls, value: Any, location: str, inputs: dict[str, int]) -> IntNode:
        obj = fields(value, location, {"id", "op", "inputs", "width"}, {"dense"})
        name = identifier(obj["id"], member(location, "id"))
        if name in inputs:
            fail("duplicate", location, name)
        op = enum_text(obj["op"], member(location, "op"), OPS)
        refs = array(obj["inputs"], member(location, "inputs"), minimum=1)
        sources = tuple(identifier(ref, member(member(location, "inputs"), index))
                        for index, ref in enumerate(refs))
        validate_arity(op, len(sources), member(location, "inputs"))
        for ref in sources:
            if ref not in inputs:
                fail("reference", location, f"{ref} must be defined earlier")
        size = width(obj["width"], member(location, "width"))
        in_widths = tuple(inputs[source] for source in sources)
        if op == "dense":
            if "dense" not in obj:
                fail("missing", location, "dense parameters")
            params = DenseParameters.from_dict(obj["dense"], member(location, "dense"),
                                               in_widths[0], size)
            return cls(name, op, sources, size, params)
        if "dense" in obj:
            fail("unknown", location, f"{op} does not accept dense parameters")
        if op == "add" and in_widths[0] != in_widths[1]:
            fail("shape", location, "add input widths differ")
        expected = sum(in_widths) if op == "concat" else in_widths[0]
        if expected != size:
            fail("shape", location, f"expected output width {expected}")
        return cls(name, op, sources, size)


@dataclass(frozen=True, slots=True)
class IntModel:
    name: str
    graph_digest: str
    calibration_digest: str
    inputs: tuple[Port, ...]
    nodes: tuple[IntNode, ...]
    outputs: tuple[str, ...]
    scales: Mapping[str, float]
    widths: Mapping[str, int]
    digest: str

    @property
    def signal_names(self) -> tuple[str, ...]:
        return tuple(self.widths)

    def node(self, name: str) -> IntNode:
        for candidate in self.nodes:
            if candidate.name == name:
                return candidate
        fail("reference", "integer-graph", f"unknown node {name}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "graph_digest": self.graph_digest,
            "calibration_digest": self.calibration_digest,
            "scheme": SCHEME,
            "rounding": ROUNDING,
            "inputs": [port.to_dict() for port in self.inputs],
            "nodes": [node.to_dict() for node in self.nodes],
            "outputs": list(self.outputs),
            "scales": dict(self.scales),
        }

    @classmethod
    def from_dict(cls, value: Any, location: str = "integer-graph") -> IntModel:
        obj = fields(value, location, {"name", "graph_digest", "calibration_digest", "scheme",
                                       "rounding", "inputs", "nodes", "outputs", "scales"})
        name = string(obj["name"], member(location, "name"))
        graph_digest = digest_text(obj["graph_digest"], member(location, "graph_digest"))
        calibration_digest = digest_text(obj["calibration_digest"], member(location, "calibration_digest"))
        enum_text(obj["scheme"], member(location, "scheme"), (SCHEME,))
        enum_text(obj["rounding"], member(location, "rounding"), (ROUNDING,))
        ports_path = member(location, "inputs")
        nodes_path = member(location, "nodes")
        raw_inputs = array(obj["inputs"], ports_path, minimum=1)
        raw_nodes = array(obj["nodes"], nodes_path)
        if len(raw_inputs) + len(raw_nodes) > MAX_SIGNALS:
            fail("capacity", location, f"limit is {MAX_SIGNALS} signals")
        ports = tuple(Port.from_dict(item, member(ports_path, index))
                      for index, item in enumerate(raw_inputs))
        unique(tuple(port.name for port in ports), ports_path)
        widths = {port.name: port.width for port in ports}
        nodes = []
        for index, item in enumerate(raw_nodes):
            node = IntNode.from_dict(item, member(nodes_path, index), widths)
            widths[node.name] = node.width
            nodes.append(node)
        outputs_path = member(location, "outputs")
        raw_outputs = array(obj["outputs"], outputs_path, minimum=1)
        outputs = tuple(identifier(item, member(outputs_path, index))
                        for index, item in enumerate(raw_outputs))
        unique(outputs, outputs_path)
        for output in outputs:
            if output not in widths:
                fail("reference", outputs_path, output)
        scales_path = member(location, "scales")
        raw_scales = fields(obj["scales"], scales_path, set(widths))
        exact_keys(raw_scales, set(widths), scales_path)
        scales = {item: scale_value(raw_scales[item], member(scales_path, item))
                  for item in widths}
        ordered_nodes = tuple(nodes)
        widths_view = MappingProxyType(widths)
        scales_view = MappingProxyType(scales)
        draft = cls(name, graph_digest, calibration_digest, ports, ordered_nodes, outputs,
                    scales_view, widths_view, "")
        return cls(name, graph_digest, calibration_digest, ports, ordered_nodes, outputs,
                   scales_view, widths_view, content_digest(draft.to_dict()))
