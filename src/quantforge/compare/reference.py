
"""Independent scalar references for source float and executable int8 graphs.

The reference interprets the source and persisted model directly. It does
not consume a prepared integer plan or production rounding primitives.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from types import MappingProxyType
from typing import Any, Mapping

from ..graph.contracts import fail
from ..graph.execute import bind_inputs
from ..graph.model import Graph, Node
from ..graph.tensor import IntVector, Vector
from ..quant import IntModel, IntNode
from ..quant.numeric import ScaleSpec


def _binary64(exact: Fraction, location: str) -> float:
    try:
        value = float(exact)
    except OverflowError:
        fail("float-overflow", location, "floating reference exceeds binary64")
    if not math.isfinite(value):
        fail("float-overflow", location, "floating reference exceeds binary64")
    return value


def _float_node(node: Node, signals: dict[str, Vector]) -> Vector:
    sources = [signals[name] for name in node.inputs]
    first = sources[0]
    if node.op == "dense":
        weights = node.weights
        assert weights is not None
        output = []
        for channel in range(weights.output_width):
            accumulator = Fraction(node.bias[channel])
            for input_index, value in enumerate(first):
                coefficient = weights.coefficient(channel, input_index)
                accumulator += Fraction(value) * Fraction(coefficient)
            output.append(_binary64(accumulator, node.name))
        return tuple(output)
    if node.op == "relu":
        return tuple(0.0 if value <= 0.0 else value for value in first)
    if node.op == "identity":
        return first
    if node.op == "add":
        return tuple(_binary64(Fraction(value) + Fraction(sources[1][i]), node.name)
                     for i, value in enumerate(first))
    if node.op == "concat":
        result = []
        for segment in sources:
            result.extend(segment)
        return tuple(result)
    fail("unsupported", node.name, node.op)


def float_reference(graph: Graph, inputs: Any) -> Mapping[str, Vector]:
    signals = bind_inputs(graph.inputs, inputs)
    for node in graph.nodes:
        signals[node.name] = _float_node(node, signals)
    return MappingProxyType(signals)


@dataclass(frozen=True, slots=True)
class RefSignal:
    codes: IntVector
    below: int
    above: int


# Rational form of a signal's scale: one Fraction or one per channel.
RefScale = Fraction | tuple[Fraction, ...]


def _ref_scale(spec: ScaleSpec) -> RefScale:
    if isinstance(spec, tuple):
        return tuple(Fraction(scale) for scale in spec)
    return Fraction(spec)


def _channel_scale(scales: Mapping[str, RefScale], name: str, channel: int) -> Fraction:
    spec = scales[name]
    return spec[channel] if isinstance(spec, tuple) else spec


def _integer_codes(units: list[Fraction], scale: RefScale) -> RefSignal:
    values = []
    below = 0
    above = 0
    for channel, unit in enumerate(units):
        channel_scale = scale[channel] if isinstance(scale, tuple) else scale
        raw = round(unit / channel_scale)
        if raw < -127:
            values.append(-127)
            below += 1
        elif raw > 127:
            values.append(127)
            above += 1
        else:
            values.append(raw)
    return RefSignal(tuple(values), below, above)


def _scaled_node(node: IntNode, source: Mapping[str, RefSignal],
                 scales: dict[str, RefScale]) -> tuple[list[Fraction], RefScale]:
    first_ref = node.inputs[0]
    first = source[first_ref].codes
    first_scale = scales[first_ref]
    if node.op == "dense":
        params = node.dense
        assert params is not None
        if isinstance(first_scale, tuple):
            fail("scale", f"reference.{node.name}",
                 "dense input requires a scalar input scale")
        physical = []
        for channel_number, coefficients in enumerate(params.weights):
            accumulator = params.bias[channel_number]
            for index, coefficient in enumerate(coefficients):
                accumulator += coefficient * first[index]
            physical.append(accumulator * first_scale * Fraction(params.weight_scales[channel_number]))
        return physical, scales[node.name]
    if node.op == "relu":
        physical = [
            (_channel_scale(scales, first_ref, index) * code if code > 0 else Fraction(0))
            for index, code in enumerate(first)
        ]
        return physical, scales[node.name]
    if node.op == "identity":
        physical = [
            _channel_scale(scales, first_ref, index) * code
            for index, code in enumerate(first)
        ]
        return physical, scales[node.name]
    if node.op == "add":
        second_ref = node.inputs[1]
        second = source[second_ref].codes
        block = node.add_scales
        if block is not None:
            # Per-channel two-side scales and the channel output scale from
            # the compiled Add block: the physical sum is rounded once.
            physical = [
                block_left * first[index] + block_right * second[index]
                for index, (block_left, block_right) in enumerate(
                    zip((Fraction(value) for value in block.left),
                        (Fraction(value) for value in block.right), strict=True))
            ]
            return physical, tuple(Fraction(value) for value in block.output)
        physical = [
            _channel_scale(scales, first_ref, index) * first[index]
            + _channel_scale(scales, second_ref, index) * second[index]
            for index, code in enumerate(first)
        ]
        return physical, scales[node.name]
    if node.op == "concat":
        physical = []
        for name in node.inputs:
            for channel, code in enumerate(source[name].codes):
                physical.append(_channel_scale(scales, name, channel) * code)
        return physical, scales[node.name]
    fail("unsupported", node.name, node.op)


def integer_reference(model: IntModel, inputs: Any, *, codes: bool = False) -> Mapping[str, RefSignal]:
    scales = {name: _ref_scale(scale) for name, scale in model.scales.items()}
    signals = {}
    if codes:
        if isinstance(inputs, (list, tuple)) and len(model.inputs) == 1:
            inputs = {model.inputs[0].name: inputs}
        if not isinstance(inputs, Mapping) or inputs.keys() != {port.name for port in model.inputs}:
            fail("input-ports", "reference", "input names must match integer model ports")
        for port in model.inputs:
            raw = inputs[port.name]
            if not isinstance(raw, (list, tuple)) or len(raw) != port.width:
                fail("width", f"reference.{port.name}", f"expected vector of width {port.width}")
            if any(type(value) is not int or not -127 <= value <= 127 for value in raw):
                fail("codes", f"reference.{port.name}", "invalid int8 input")
            signals[port.name] = RefSignal(tuple(raw), 0, 0)
    else:
        for name, values in bind_inputs(model.inputs, inputs).items():
            signals[name] = _integer_codes([Fraction(value) for value in values], scales[name])
    for node in model.nodes:
        physical, target_scale = _scaled_node(node, signals, scales)
        signals[node.name] = _integer_codes(physical, target_scale)
    return MappingProxyType(signals)
