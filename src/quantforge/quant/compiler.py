
"""Freeze calibration into one runnable, symmetric int8 model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": self.nodes,
            "dense_nodes": self.dense_nodes,
            "coefficients": self.coefficients,
            "constant_signals": list(self.constant_signals),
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


def compile_model(graph: Graph, calibration: Calibration) -> Compilation:
    # Adopt the stored identity: a source that only reorders input declarations
    # compiles to the graph identity and port order the statistics belong to.
    graph = calibration.require_frozen(graph)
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
    for node in graph.nodes:
        params = None
        if node.weights is not None:
            params = compile_dense(node, calibration, scales[node.inputs[0]])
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
    return Compilation(model, CompileFacts(len(nodes), dense_count, count, tuple(constants)))
