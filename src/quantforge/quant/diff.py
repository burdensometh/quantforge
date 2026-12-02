
"""Explain differences between two executable v1 models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..graph.model import Port
from ..graph.tensor import IntVector
from .model import AddChannelScales, DenseParameters, IntModel, IntNode


@dataclass(frozen=True, slots=True)
class EndpointDelta:
    name: str
    previous: int | None
    current: int | None

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.name, "previous_width": self.previous, "current_width": self.current}


@dataclass(frozen=True, slots=True)
class AddScaleChannelDelta:
    channel: int
    previous_left: float | None
    current_left: float | None
    previous_right: float | None
    current_right: float | None
    previous_output: float | None
    current_output: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "previous_left_scale": self.previous_left,
            "current_left_scale": self.current_left,
            "previous_right_scale": self.previous_right,
            "current_right_scale": self.current_right,
            "previous_output_scale": self.previous_output,
            "current_output_scale": self.current_output,
        }


@dataclass(frozen=True, slots=True)
class AddScaleDelta:
    previous: AddChannelScales | None
    current: AddChannelScales | None
    channels: tuple[AddScaleChannelDelta, ...]

    @property
    def aligned(self) -> bool:
        return (self.previous is not None and self.current is not None
                and len(self.previous.left) == len(self.current.left)
                and len(self.previous.right) == len(self.current.right)
                and len(self.previous.output) == len(self.current.output))

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous": None if self.previous is None else self.previous.to_dict(),
            "current": None if self.current is None else self.current.to_dict(),
            "aligned": self.aligned,
            "channels": [item.to_dict() for item in self.channels],
        }


def _add_scale_delta(previous: AddChannelScales | None,
                      current: AddChannelScales | None) -> AddScaleDelta | None:
    if previous is None and current is None:
        return None
    old_triple = None if previous is None else (previous.left, previous.right, previous.output)
    new_triple = None if current is None else (current.left, current.right, current.output)
    channels: list[AddScaleChannelDelta] = []
    width = max(
        (len(vector) for triple in (old_triple, new_triple) if triple is not None
         for vector in triple),
        default=0,
    )
    for channel in range(width):
        def pick(triple: tuple[tuple[float, ...], ...] | None, side: int) -> float | None:
            if triple is None:
                return None
            vector = triple[side]
            return vector[channel] if channel < len(vector) else None
        old_values = tuple(pick(old_triple, side) for side in range(3))
        new_values = tuple(pick(new_triple, side) for side in range(3))
        if old_values != new_values:
            channels.append(AddScaleChannelDelta(channel, old_values[0], new_values[0],
                                                 old_values[1], new_values[1],
                                                 old_values[2], new_values[2]))
    if not channels and previous == current:
        return None
    return AddScaleDelta(previous, current, tuple(channels))


@dataclass(frozen=True, slots=True)
class ChannelDelta:
    channel: int
    old_scale: float
    new_scale: float
    old_bias: int
    new_bias: int
    changed_codes: int
    max_code_delta: int
    first_changed_code: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "previous_scale": self.old_scale,
            "current_scale": self.new_scale,
            "previous_bias": self.old_bias,
            "current_bias": self.new_bias,
            "changed_codes": self.changed_codes,
            "max_code_delta": self.max_code_delta,
            "first_changed_code": self.first_changed_code,
        }


@dataclass(frozen=True, slots=True)
class DenseDelta:
    previous_axis: int
    current_axis: int
    previous_shape: tuple[int, int]
    current_shape: tuple[int, int]
    channels: tuple[ChannelDelta, ...]

    @property
    def aligned(self) -> bool:
        return self.previous_shape == self.current_shape

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_axis": self.previous_axis,
            "current_axis": self.current_axis,
            "previous_shape": list(self.previous_shape),
            "current_shape": list(self.current_shape),
            "aligned": self.aligned,
            "channels": [item.to_dict() for item in self.channels],
        }


def _code_delta(previous: IntVector, current: IntVector) -> tuple[int, int, int | None]:
    count = 0
    largest = 0
    first = None
    for index, (left, right) in enumerate(zip(previous, current, strict=True)):
        if left != right:
            count += 1
            largest = max(largest, abs(right - left))
            if first is None:
                first = index
    return count, largest, first


def _dense_delta(previous: DenseParameters, current: DenseParameters) -> DenseDelta:
    old_shape = (len(previous.weights), len(previous.weights[0]))
    new_shape = (len(current.weights), len(current.weights[0]))
    rows = []
    if old_shape == new_shape:
        for index, (left, right) in enumerate(zip(previous.weights, current.weights, strict=True)):
            old_scale, new_scale = previous.weight_scales[index], current.weight_scales[index]
            old_bias, new_bias = previous.bias[index], current.bias[index]
            if left == right and old_scale == new_scale and old_bias == new_bias:
                continue
            count, largest, first = _code_delta(left, right)
            rows.append(ChannelDelta(index, old_scale, new_scale, old_bias, new_bias,
                                     count, largest, first))
    return DenseDelta(previous.source_axis, current.source_axis, old_shape, new_shape, tuple(rows))


@dataclass(frozen=True, slots=True)
class NodeDelta:
    name: str
    previous_op: str | None
    current_op: str | None
    previous_inputs: tuple[str, ...]
    current_inputs: tuple[str, ...]
    previous_width: int | None
    current_width: int | None
    dense: DenseDelta | None
    add_scales: AddScaleDelta | None = None

    @property
    def wiring_changed(self) -> bool:
        return ((self.previous_op, self.previous_inputs, self.previous_width) !=
                (self.current_op, self.current_inputs, self.current_width))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.name,
            "previous_op": self.previous_op,
            "current_op": self.current_op,
            "previous_inputs": list(self.previous_inputs),
            "current_inputs": list(self.current_inputs),
            "previous_width": self.previous_width,
            "current_width": self.current_width,
            "wiring_changed": self.wiring_changed,
            "dense": None if self.dense is None else self.dense.to_dict(),
            "add_scales": None if self.add_scales is None else self.add_scales.to_dict(),
        }


def _node_delta(name: str, previous: IntNode | None, current: IntNode | None) -> NodeDelta:
    dense = None
    add_scales = None
    if previous is not None and current is not None:
        if previous.dense is not None and current.dense is not None and previous.dense != current.dense:
            dense = _dense_delta(previous.dense, current.dense)
        if previous.add_scales != current.add_scales:
            add_scales = _add_scale_delta(previous.add_scales, current.add_scales)
    return NodeDelta(
        name,
        None if previous is None else previous.op,
        None if current is None else current.op,
        () if previous is None else previous.inputs,
        () if current is None else current.inputs,
        None if previous is None else previous.width,
        None if current is None else current.width,
        dense,
        add_scales,
    )


@dataclass(frozen=True, slots=True)
class ScaleDelta:
    name: str
    previous: float | None
    current: float | None

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.name, "previous_scale": self.previous, "current_scale": self.current}


@dataclass(frozen=True, slots=True)
class ModelDelta:
    previous: IntModel
    current: IntModel
    ports: tuple[EndpointDelta, ...]
    nodes: tuple[NodeDelta, ...]
    scales: tuple[ScaleDelta, ...]

    @property
    def same_graph(self) -> bool:
        return self.previous.graph_digest == self.current.graph_digest

    @property
    def same_calibration(self) -> bool:
        return self.previous.calibration_digest == self.current.calibration_digest

    @property
    def same_payload(self) -> bool:
        return self.previous.digest == self.current.digest

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous": self.previous.digest,
            "current": self.current.digest,
            "same_graph": self.same_graph,
            "same_calibration": self.same_calibration,
            "same_payload": self.same_payload,
            "previous_input_order": [port.name for port in self.previous.inputs],
            "current_input_order": [port.name for port in self.current.inputs],
            "previous_output_order": list(self.previous.outputs),
            "current_output_order": list(self.current.outputs),
            "inputs": [port.to_dict() for port in self.ports],
            "nodes": [node.to_dict() for node in self.nodes],
            "scales": [entry.to_dict() for entry in self.scales],
        }


def _compare_ports(previous: tuple[Port, ...], current: tuple[Port, ...]) -> tuple[EndpointDelta, ...]:
    old_ports = {port.name: port.width for port in previous}
    new_ports = {port.name: port.width for port in current}
    return tuple(EndpointDelta(name, old_ports.get(name), new_ports.get(name))
                 for name in dict.fromkeys((*old_ports, *new_ports))
                 if old_ports.get(name) != new_ports.get(name))


def diff_models(previous: IntModel, current: IntModel) -> ModelDelta:
    old_nodes = {node.name: node for node in previous.nodes}
    new_nodes = {node.name: node for node in current.nodes}
    nodes = tuple(_node_delta(name, old_nodes.get(name), new_nodes.get(name))
                  for name in dict.fromkeys((*old_nodes, *new_nodes))
                  if old_nodes.get(name) != new_nodes.get(name))
    scales = tuple(ScaleDelta(name, previous.scales.get(name), current.scales.get(name))
                   for name in dict.fromkeys((*previous.signal_names, *current.signal_names))
                   if previous.scales.get(name) != current.scales.get(name))
    return ModelDelta(previous, current, _compare_ports(previous.inputs, current.inputs), nodes, scales)
