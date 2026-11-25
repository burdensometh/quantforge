
"""Read-only topology inspection for a source graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .contracts import fail, unique
from .model import Graph


@dataclass(frozen=True, slots=True)
class SignalInfo:
    name: str
    operation: str
    width: int
    parents: tuple[str, ...]
    consumers: tuple[str, ...]
    output: bool
    depth: int
    weights: int
    physical_axis: int | None
    active_for: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.name,
            "op": self.operation,
            "width": self.width,
            "parents": list(self.parents),
            "consumers": list(self.consumers),
            "output": self.output,
            "depth": self.depth,
            "coefficients": self.weights,
            "physical_output_axis": self.physical_axis,
            "active_for": list(self.active_for),
        }


@dataclass(frozen=True, slots=True)
class GraphInspection:
    digest: str
    name: str
    selected_outputs: tuple[str, ...]
    signals: tuple[SignalInfo, ...]

    def to_dict(self) -> dict[str, Any]:
        relevant = [signal for signal in self.signals if signal.active_for]
        return {
            "digest": self.digest,
            "name": self.name,
            "selected_outputs": list(self.selected_outputs),
            "active_signal_count": len(relevant),
            "inactive_signal_count": len(self.signals) - len(relevant),
            "largest_depth": max(item.depth for item in relevant),
            "total_coefficients": sum(item.weights for item in self.signals),
            "active_coefficients": sum(item.weights for item in relevant),
            "signals": [item.to_dict() for item in self.signals],
        }


def inspect_graph(graph: Graph, outputs: tuple[str, ...] | None = None) -> GraphInspection:
    selected = graph.outputs if outputs is None else outputs
    if not selected:
        fail("selection", "graph.outputs", "choose at least one output")
    unique(selected, "graph.outputs")
    for output in selected:
        if output not in graph.outputs:
            fail("selection", "graph.outputs", f"{output} is not a declared output")
    ancestry = {output: set(graph.ancestors((output,))) for output in selected}
    producers = graph.producers()
    consumers = graph.consumers()
    depths: dict[str, int] = {}
    signals = []
    for name, size in graph.widths.items():
        producer = producers.get(name)
        parents = () if producer is None else producer.inputs
        depth = 0 if not parents else 1 + max(depths[parent] for parent in parents)
        depths[name] = depth
        weights = None if producer is None else producer.weights
        signal = SignalInfo(
            name=name,
            operation="input" if producer is None else producer.op,
            width=size,
            parents=parents,
            consumers=consumers[name],
            output=name in graph.outputs,
            depth=depth,
            weights=0 if weights is None else weights.input_width * weights.output_width,
            physical_axis=None if weights is None else weights.output_axis,
            active_for=tuple(output for output, ancestors in ancestry.items() if name in ancestors),
        )
        signals.append(signal)
    return GraphInspection(graph.digest, graph.name, selected, tuple(signals))
