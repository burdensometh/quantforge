
"""Explain where observed error comes from for a selected sample and signal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..graph.contracts import fail
from ..graph.model import Graph
from ..kernel import Runner
from ..quant import IntModel
from .analyze import check_pair
from .reference import float_reference, integer_reference


@dataclass(frozen=True, slots=True)
class Measurement:
    channel: int
    reference: float
    code: int
    dequantized: float
    expected_integer: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "reference": self.reference,
            "code": self.code,
            "dequantized": self.dequantized,
            "expected_integer": self.expected_integer,
            "integer_agrees": self.code == self.expected_integer,
        }


@dataclass(frozen=True, slots=True)
class SampleMeasurement:
    model_digest: str
    signal: str
    scale: float
    saturation: tuple[int, int]
    reference_saturation: tuple[int, int]
    channels: tuple[Measurement, ...]
    fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_digest": self.model_digest,
            "signal": self.signal,
            "scale": self.scale,
            "fallback": self.fallback,
            "below": self.saturation[0],
            "above": self.saturation[1],
            "reference_below": self.reference_saturation[0],
            "reference_above": self.reference_saturation[1],
            "channels": [entry.to_dict() for entry in self.channels],
        }


def measure_sample(graph: Graph, model: IntModel, inputs: Any, signal: str) -> SampleMeasurement:
    check_pair(graph, model)
    if signal not in model.widths:
        fail("selection", "measure", f"unknown signal {signal}")
    float_result = float_reference(graph, inputs)[signal]
    int_result = integer_reference(model, inputs)[signal]
    executed = Runner(model).run(inputs, trace=True)
    assert executed.trace is not None
    trace = executed.trace[signal]
    scale = model.scales[signal]
    producer = next((node for node in model.nodes if node.name == signal), None)
    fallback = producer is not None and producer.dense is not None \
        and producer.dense.fallback is not None
    rows = tuple(
        Measurement(index, floated, code, code * scale, expected)
        for index, (floated, code, expected) in enumerate(zip(float_result, trace, int_result.codes,
                                                               strict=True))
    )
    event = executed.saturation[signal]
    return SampleMeasurement(model.digest, signal, scale, (event.below, event.above),
                             (int_result.below, int_result.above), rows, fallback)
