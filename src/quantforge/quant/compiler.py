
"""Freeze calibration into one runnable, symmetric int8 model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from ..calibrate import Calibration
from ..graph.contracts import fail
from ..graph.model import Graph, Node
from .model import DenseParameters, IntModel, IntNode
from .numeric import ROUNDING, SCHEME, bias_code, choose_scale, encoding


@dataclass(frozen=True, slots=True)
class CompileFacts:
    nodes: int
    dense_nodes: int
    coefficients: int
    constant_signals: tuple[str, ...]
    reused_nodes: tuple[str, ...] = ()
    reused_coefficients: int = 0
    rebuilt_nodes: tuple[str, ...] = ()

    @property
    def rebuilt_coefficients(self) -> int:
        return self.coefficients - self.reused_coefficients

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": self.nodes,
            "dense_nodes": self.dense_nodes,
            "coefficients": self.coefficients,
            "constant_signals": list(self.constant_signals),
            "reused_nodes": list(self.reused_nodes),
            "reused_coefficients": self.reused_coefficients,
            "rebuilt_nodes": list(self.rebuilt_nodes),
            "rebuilt_coefficients": self.rebuilt_coefficients,
        }


@dataclass(frozen=True, slots=True)
class Compilation:
    model: IntModel
    facts: CompileFacts


def compile_dense(node: Node, calibration: Calibration, input_scale: float) -> DenseParameters:
    weights = node.weights
    assert weights is not None
    observed = calibration.weights[node.name]
    input_rows = weights.channels()
    scales = []
    encoded = []
    biases = []
    for index, (row, stats, bias) in enumerate(zip(input_rows, observed.channels, node.bias, strict=True)):
        prefix = f"compile.{node.name}.channel[{index}]"
        magnitude = stats.magnitude
        assert magnitude is not None
        scale = choose_scale(magnitude, f"{prefix}.scale")
        scales.append(scale)
        encoded.append(tuple(encoding(value, scale) for value in row))
        biases.append(bias_code(bias, input_scale, scale, f"{prefix}.bias"))
    return DenseParameters(observed.axis, tuple(scales), tuple(encoded), tuple(biases))


def _donor_pool(graph: Graph, reuse: Iterable[IntModel]) -> tuple[IntModel, ...]:
    donors = tuple(reuse)
    for index, donor in enumerate(donors):
        if donor.graph_digest != graph.digest:
            fail("reuse-identity", f"compile.reuse[{index}]",
                 "reuse model belongs to a different graph")
    return donors


def _reused_dense(donors: tuple[IntModel, ...], node: Node, input_scale: float,
                  location: str) -> DenseParameters | None:
    weights = node.weights
    assert weights is not None
    source = node.inputs[0]
    for donor in donors:
        candidate = next((item for item in donor.nodes if item.name == node.name), None)
        if candidate is None:
            continue
        if candidate.op != node.op or candidate.inputs != node.inputs or candidate.dense is None:
            fail("reuse-contract", location, f"reuse model node {node.name} changed shape")
        if candidate.dense.source_axis != weights.output_axis:
            fail("reuse-contract", location, f"reuse model node {node.name} changed layout")
        if donor.scales.get(source) == input_scale:
            return candidate.dense
    return None


def compile_model(graph: Graph, calibration: Calibration, *,
                  reuse: Iterable[IntModel] = ()) -> Compilation:
    calibration.require_frozen(graph)
    donors = _donor_pool(graph, reuse)
    scales = {}
    constants = []
    for name in graph.signal_names:
        observed = calibration.signals[name]
        max_abs = observed.magnitude
        if max_abs is None:
            fail("empty-range", f"compile.{name}", "signal has no observations")
        scales[name] = choose_scale(max_abs, f"compile.{name}.scale")
        if observed.low == observed.high:
            constants.append(name)
    nodes = []
    dense_count = 0
    count = 0
    reused_names = []
    reused_count = 0
    rebuilt_names = []
    for node in graph.nodes:
        params = None
        if node.weights is not None:
            location = f"compile.{node.name}"
            input_scale = scales[node.inputs[0]]
            params = _reused_dense(donors, node, input_scale, location)
            if params is None:
                params = compile_dense(node, calibration, input_scale)
                rebuilt_names.append(node.name)
            else:
                reused_names.append(node.name)
                reused_count += node.weights.input_width * node.weights.output_width
            dense_count += 1
            count += node.weights.input_width * node.weights.output_width
        nodes.append(IntNode(node.name, node.op, node.inputs, graph.widths[node.name], params))
    payload = {
        "name": graph.name,
        "graph_digest": graph.digest,
        "calibration_digest": calibration.digest,
        "scheme": SCHEME,
        "rounding": ROUNDING,
        "inputs": [port.to_dict() for port in graph.inputs],
        "nodes": [node.to_dict() for node in nodes],
        "outputs": list(graph.outputs),
        "scales": scales,
    }
    model = IntModel.from_dict(payload)
    facts = CompileFacts(len(nodes), dense_count, count, tuple(constants),
                         tuple(reused_names), reused_count, tuple(rebuilt_names))
    return Compilation(model, facts)
