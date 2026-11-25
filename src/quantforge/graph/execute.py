
"""Floating execution used for range observation."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

from .contracts import fail
from .model import Graph, Node, Port
from .tensor import Vector, checked_fsum, vector


def bind_inputs(ports: tuple[Port, ...], source: Any,
                location: str = "inputs") -> dict[str, Vector]:
    if isinstance(source, (list, tuple)) and len(ports) == 1:
        port = ports[0]
        return {port.name: vector(source, port.width, f"{location}.{port.name}")}
    if not isinstance(source, Mapping):
        fail("type", location, "expected an input object")
    expected = {port.name for port in ports}
    if source.keys() != expected:
        missing = sorted(expected.difference(source))
        extra = sorted(source.keys() - expected, key=str)
        fail("input-ports", location, f"missing={missing}, extra={extra}")
    return {
        port.name: vector(source[port.name], port.width, f"{location}.{port.name}")
        for port in ports
    }


def dense(node: Node, inputs: Vector) -> Vector:
    weights = node.weights
    assert weights is not None
    channels = weights.channels()
    return tuple(
        checked_fsum((bias, checked_fsum((value * coeff for value, coeff in
                                          zip(inputs, row, strict=True)), node.name)), node.name)
        for row, bias in zip(channels, node.bias, strict=True)
    )


def apply(node: Node, sources: tuple[Vector, ...]) -> Vector:
    if node.op == "dense":
        return dense(node, sources[0])
    if node.op == "relu":
        return tuple(max(0.0, value) for value in sources[0])
    if node.op == "add":
        return tuple(checked_fsum((left, right), node.name)
                     for left, right in zip(*sources, strict=True))
    if node.op == "concat":
        return tuple(value for source in sources for value in source)
    if node.op == "identity":
        return sources[0]
    fail("unsupported", node.name, node.op)


@dataclass(frozen=True, slots=True)
class FloatRun:
    outputs: Mapping[str, Vector]
    signals: Mapping[str, Vector]


def evaluate(graph: Graph, inputs: Any) -> FloatRun:
    values = bind_inputs(graph.inputs, inputs)
    for node in graph.nodes:
        sources = tuple(values[name] for name in node.inputs)
        values[node.name] = apply(node, sources)
    selected = {name: values[name] for name in graph.outputs}
    return FloatRun(MappingProxyType(selected), MappingProxyType(values))
