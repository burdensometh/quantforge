
"""Inspect the integer evidence for selected values from one execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..graph.contracts import fail
from ..quant import IntModel, IntNode
from ..quant.numeric import scale_at
from .executor import Runner
from .ops import Saturation


@dataclass(frozen=True, slots=True)
class Operand:
    name: str
    index: int
    code: int
    scale: float

    def to_dict(self) -> dict[str, Any]:
        return {"signal": self.name, "index": self.index, "code": self.code, "scale": self.scale}


@dataclass(frozen=True, slots=True)
class DenseWitness:
    input_signal: str
    input_width: int
    source_axis: int
    input_scale: float
    weight_scale: float
    bias: int
    dot: int

    @property
    def accumulator(self) -> int:
        return self.dot + self.bias

    def to_dict(self) -> dict[str, Any]:
        return {
            "input": self.input_signal,
            "input_width": self.input_width,
            "source_axis": self.source_axis,
            "input_scale": self.input_scale,
            "weight_scale": self.weight_scale,
            "bias": self.bias,
            "dot": self.dot,
            "accumulator": self.accumulator,
        }


@dataclass(frozen=True, slots=True)
class ValueWitness:
    signal: str
    index: int
    operation: str
    code: int
    scale: float
    operands: tuple[Operand, ...] = ()
    dense: DenseWitness | None = None

    @property
    def value(self) -> float:
        return self.code * self.scale

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "index": self.index,
            "op": self.operation,
            "code": self.code,
            "scale": self.scale,
            "value": self.value,
            "operands": [entry.to_dict() for entry in self.operands],
            "dense": None if self.dense is None else self.dense.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class SignalWitness:
    signal: str
    size: int
    saturation: Saturation
    values: tuple[ValueWitness, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "width": self.size,
            "saturation": self.saturation.to_dict(),
            "values": [item.to_dict() for item in self.values],
        }


@dataclass(frozen=True, slots=True)
class ExecutionWitness:
    model_digest: str
    source_codes: bool
    selected: tuple[SignalWitness, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_digest": self.model_digest,
            "source_codes": self.source_codes,
            "signals": [entry.to_dict() for entry in self.selected],
        }


def _positions(model: IntModel, node: IntNode, index: int) -> tuple[tuple[str, int], ...]:
    if node.op != "concat":
        return tuple((name, index) for name in node.inputs)
    for name in node.inputs:
        width = model.widths[name]
        if index < width:
            return ((name, index),)
        index -= width
    fail("index", f"trace.{node.name}", "concatenation index is outside source segments")


def _operand_scale(model: IntModel, node: IntNode, ref: str, position: int) -> float:
    """Scale of one traced operand at its channel position.

    An Add node's explicit per-channel block declares the scales of its two
    sides directly; every other operand uses the producing signal's
    effective scale (scalar or per-channel vector).
    """
    block = node.add_scales
    if node.op == "add" and block is not None:
        if ref == node.inputs[0]:
            return block.left[position]
        if ref == node.inputs[1]:
            return block.right[position]
    return scale_at(model.output_scale_spec(ref), position)


def _diagnose_dense(model: IntModel, node: IntNode, index: int,
                    inputs: tuple[int, ...]) -> DenseWitness:
    params = node.dense
    assert params is not None
    source = node.inputs[0]
    dot = sum(code * coeff for code, coeff in zip(inputs, params.weights[index], strict=True))
    return DenseWitness(source, len(inputs), params.source_axis, model.scales[source],
                        params.weight_scales[index], params.bias[index], dot)


def explain(model: IntModel, inputs: Any, targets: dict[str, tuple[int, ...]] | None = None, *,
            codes: bool = False) -> ExecutionWitness:
    selected = targets if targets is not None else {
        name: tuple(range(model.widths[name])) for name in model.outputs
    }
    if not selected:
        fail("selection", "trace", "select at least one value")
    for name, positions in selected.items():
        if name not in model.widths:
            fail("selection", "trace", f"unknown signal {name}")
        if not positions or len(set(positions)) != len(positions):
            fail("selection", f"trace.{name}", "indices must be nonempty and unique")
        if any(type(index) is not int or not 0 <= index < model.widths[name] for index in positions):
            fail("index", f"trace.{name}", "index is outside the signal width")
    runner = Runner(model)
    execute = runner.run_codes if codes else runner.run
    result = execute(inputs, trace=True)
    assert result.trace is not None
    trace = result.trace
    producers = {node.name: node for node in model.nodes}
    witnesses = []
    for name, positions in selected.items():
        node = producers.get(name)
        operation = "input" if node is None else node.op
        samples = []
        for index in positions:
            dense = None
            operands = ()
            if node is not None:
                if node.dense is not None:
                    dense = _diagnose_dense(model, node, index, trace[node.inputs[0]])
                else:
                    operands = tuple(Operand(ref, pos, trace[ref][pos],
                                             _operand_scale(model, node, ref, pos))
                                     for ref, pos in _positions(model, node, index))
            samples.append(ValueWitness(name, index, operation, trace[name][index],
                                        scale_at(model.output_scale_spec(name), index),
                                        operands, dense))
        witnesses.append(SignalWitness(name, model.widths[name], result.saturation[name],
                                       tuple(samples)))
    return ExecutionWitness(model.digest, codes, tuple(witnesses))
