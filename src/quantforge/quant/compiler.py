
"""Freeze calibration into one runnable, symmetric int8 model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..calibrate import Calibration
from ..graph.contracts import fail
from ..graph.model import Graph, Node
from .model import DenseParameters, FallbackParameters, IntModel, IntNode
from .numeric import ROUNDING, SCHEME, bias_code, choose_scale, encoding


@dataclass(frozen=True, slots=True)
class CompileFacts:
    nodes: int
    dense_nodes: int
    coefficients: int
    constant_signals: tuple[str, ...]
    float_fallback: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        result = {
            "nodes": self.nodes,
            "dense_nodes": self.dense_nodes,
            "coefficients": self.coefficients,
            "constant_signals": list(self.constant_signals),
        }
        if self.float_fallback:
            result["float_fallback"] = list(self.float_fallback)
        return result


@dataclass(frozen=True, slots=True)
class Compilation:
    model: IntModel
    facts: CompileFacts


def compile_dense(node: Node, calibration: Calibration, input_scale: float, *,
                  fallback: bool = False) -> DenseParameters:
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
    source = None
    if fallback:
        source = FallbackParameters(input_rows, node.bias)
    return DenseParameters(observed.axis, tuple(scales), tuple(encoded), tuple(biases), source)


def compile_model(graph: Graph, calibration: Calibration, *,
                  fallback: tuple[str, ...] | None = None) -> Compilation:
    calibration.require_frozen(graph)
    chosen = _validate_fallback(graph, fallback)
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
            params = compile_dense(node, calibration, scales[node.inputs[0]],
                                   fallback=node.name in chosen)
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
    return Compilation(model, CompileFacts(len(nodes), dense_count, count, tuple(constants),
                                          chosen))


def _validate_fallback(graph: Graph, fallback: tuple[str, ...] | None) -> tuple[str, ...]:
    if fallback is None:
        return ()
    if isinstance(fallback, str):
        fail("type", "compile.fallback", "expected a sequence of Dense node names")
    names = tuple(fallback)
    for name in names:
        if not isinstance(name, str) or not name:
            fail("type", "compile.fallback", "expected a nonempty node name")
    if len(set(names)) != len(names):
        fail("duplicate", "compile.fallback", "fallback layers must be unique")
    by_name = {node.name: node for node in graph.nodes}
    for name in names:
        node = by_name.get(name)
        if node is None:
            fail("reference", "compile.fallback", f"unknown node {name}")
        if node.op != "dense":
            fail("unsupported", "compile.fallback", f"{name} is not a Dense layer")
    return names
