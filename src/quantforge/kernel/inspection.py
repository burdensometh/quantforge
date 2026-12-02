
"""Read-only preparation and workload description for an integer model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..graph.contracts import fail
from ..quant import IntModel, prepare
from ..quant.numeric import BIAS_MIN, BIAS_MAX, QMAX, ROUNDING, SCHEME


@dataclass(frozen=True, slots=True)
class NodeWork:
    name: str
    operation: str
    input_widths: tuple[int, ...]
    output_width: int
    coefficients: int
    max_abs_bias: int
    accumulator_bound: int | None
    conversions: int
    fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        result = {
            "id": self.name,
            "op": self.operation,
            "input_widths": list(self.input_widths),
            "output_width": self.output_width,
            "coefficients": self.coefficients,
            "max_abs_bias": self.max_abs_bias,
            "accumulator_bound": self.accumulator_bound,
            "conversions": self.conversions,
        }
        if self.fallback:
            result["float_fallback"] = True
        return result


def work(model: IntModel) -> tuple[NodeWork, ...]:
    steps = prepare(model).steps
    projections = []
    for step in steps:
        node = step.node
        incoming = tuple(model.widths[name] for name in node.inputs)
        coefficients = 0
        max_abs_bias = 0
        accumulator_bound = None
        fallback = False
        if node.dense is not None:
            parameters = node.dense
            coefficients = node.width * incoming[0]
            max_abs_bias = max(abs(value) for value in parameters.bias)
            if any(value < BIAS_MIN or value > BIAS_MAX for value in parameters.bias):
                fail("bias", f"work.{node.name}", "bias falls outside the v1 encoding")
            fallback = parameters.fallback is not None
            if not fallback:
                accumulator_bound = max(
                    abs(bias) + QMAX * sum(abs(weight) for weight in row)
                    for row, bias in zip(parameters.weights, parameters.bias, strict=True)
                )
        projections.append(NodeWork(node.name, node.op, incoming, node.width,
                                    coefficients, max_abs_bias, accumulator_bound, node.width,
                                    fallback))
    return tuple(projections)


def summarize(model: IntModel) -> dict[str, Any]:
    nodes = work(model)
    return {
        "model_digest": model.digest,
        "graph_digest": model.graph_digest,
        "calibration_digest": model.calibration_digest,
        "scheme": SCHEME,
        "rounding": ROUNDING,
        "inputs": [port.to_dict() for port in model.inputs],
        "outputs": {name: model.widths[name] for name in model.outputs},
        "signal_values_per_sample": sum(model.widths.values()),
        "dense_coefficients": sum(node.coefficients for node in nodes),
        "nodes": [node.to_dict() for node in nodes],
    }
