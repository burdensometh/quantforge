
"""Prepare reusable per-operator integer scale conversions."""

from __future__ import annotations

from dataclasses import dataclass

from ..graph.contracts import fail
from .model import IntModel, IntNode
from .numeric import AddRatio, Ratio


@dataclass(frozen=True, slots=True)
class FloatPath:
    """Dequantize the integer input, then evaluate with the source weights."""

    input_scale: float
    output_scale: float


@dataclass(frozen=True, slots=True)
class Step:
    node: IntNode
    ratios: tuple[Ratio, ...] = ()
    add_ratio: AddRatio | None = None
    float_path: FloatPath | None = None


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    model: IntModel
    steps: tuple[Step, ...]


def prepare(model: IntModel) -> ExecutionPlan:
    units = model.scales
    steps = []
    for node in model.nodes:
        target = units[node.name]
        sources = tuple(units[name] for name in node.inputs)
        if node.op == "dense":
            if node.dense is None:
                fail("missing", f"plan.{node.name}", "dense parameters")
            ratios = tuple(Ratio.between(sources[0], target, scale)
                           for scale in node.dense.weight_scales)
            path = None
            if node.dense.fallback is not None:
                path = FloatPath(sources[0], target)
            steps.append(Step(node, ratios, float_path=path))
        elif node.op == "add":
            steps.append(Step(node, add_ratio=AddRatio.between(*sources, target)))
        else:
            steps.append(Step(node, tuple(Ratio.between(unit, target) for unit in sources)))
    return ExecutionPlan(model, tuple(steps))
