
"""Prepare reusable per-operator integer scale conversions and output selection."""

from __future__ import annotations

from dataclasses import dataclass

from ..graph.contracts import fail, unique
from .model import IntModel
from .numeric import AddRatio, Ratio


@dataclass(frozen=True, slots=True)
class OutputSelection:
    """Requested outputs in request order plus the signals required to produce them.

    ``active`` contains every signal that has to be evaluated: the requested
    outputs and their transitive ancestors, inputs included.
    """

    requested: tuple[str, ...]
    active: frozenset[str]


def select_outputs(model: IntModel, requested: tuple[str, ...]) -> OutputSelection:
    unique(requested, "selected_outputs")
    if not requested:
        fail("selection", "selected_outputs", "select at least one output")
    declared = set(model.outputs)
    for name in requested:
        if name not in declared:
            fail("selection", "selected_outputs", f"{name} is not a declared output")
    producers = {node.name: node for node in model.nodes}
    seen: set[str] = set()
    pending = list(requested)
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            producer = producers.get(name)
            if producer is not None:
                pending.extend(producer.inputs)
    return OutputSelection(tuple(requested), frozenset(seen))


@dataclass(frozen=True, slots=True)
class Step:
    node: IntNode
    ratios: tuple[Ratio, ...] = ()
    add_ratio: AddRatio | None = None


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
            steps.append(Step(node, ratios))
        elif node.op == "add":
            steps.append(Step(node, add_ratio=AddRatio.between(*sources, target)))
        else:
            steps.append(Step(node, tuple(Ratio.between(unit, target) for unit in sources)))
    return ExecutionPlan(model, tuple(steps))
