
"""Native integer runner with optional intermediate traces and output selection."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from ..graph.contracts import fail, integer
from ..graph.execute import bind_inputs
from ..graph.tensor import IntVector, Vector
from ..quant import IntModel, OutputSelection, prepare, select_outputs
from ..quant.numeric import QMAX, QMIN
from .ops import Saturation, apply, encode


@dataclass(frozen=True, slots=True)
class IntRun:
    model_digest: str
    codes: Mapping[str, IntVector]
    outputs: Mapping[str, Vector]
    saturation: Mapping[str, Saturation]
    trace: Mapping[str, IntVector] | None
    selected_outputs: tuple[str, ...] = ()

    @property
    def reduced(self) -> bool:
        return bool(self.selected_outputs)


@dataclass(frozen=True, slots=True)
class IntBatch:
    model_digest: str
    rows: tuple[IntRun, ...]
    saturation: Mapping[str, Saturation]
    selected_outputs: tuple[str, ...] = ()

    @property
    def samples(self) -> int:
        return len(self.rows)

    @property
    def reduced(self) -> bool:
        return bool(self.selected_outputs)


def _bind_codes(model: IntModel, inputs: Any) -> dict[str, IntVector]:
    if isinstance(inputs, (tuple, list)) and len(model.inputs) == 1:
        inputs = {model.inputs[0].name: inputs}
    if not isinstance(inputs, Mapping):
        fail("type", "codes", "expected an input object")
    if inputs.keys() != {port.name for port in model.inputs}:
        fail("input-ports", "codes", "input names must match integer model ports")
    result = {}
    for port in model.inputs:
        location = f"codes.{port.name}"
        entries = inputs[port.name]
        if not isinstance(entries, (list, tuple)) or len(entries) != port.width:
            fail("width", location, f"expected vector of width {port.width}")
        result[port.name] = tuple(integer(item, f"{location}[{index}]",
                                          minimum=QMIN, maximum=QMAX)
                                  for index, item in enumerate(entries))
    return result


class Runner:
    """Executes an integer model.

    With no ``outputs`` selection the whole graph runs in topological order
    and every signal produces saturation evidence, matching the v1 behaviour.
    With a selection only the requested outputs and their necessary ancestors
    run; each shared node is still visited exactly once because the prepared
    plan is topologically ordered.
    """

    def __init__(self, model: IntModel, outputs: tuple[str, ...] | None = None) -> None:
        self.model = model
        self.plan = prepare(model)
        if outputs is None:
            self.selection: OutputSelection | None = None
            self.steps = self.plan.steps
        else:
            self.selection = select_outputs(model, outputs)
            active = self.selection.active
            self.steps = tuple(step for step in self.plan.steps
                               if step.node.name in active)

    @property
    def selected_outputs(self) -> tuple[str, ...]:
        return () if self.selection is None else self.selection.requested

    def _execute(self, values: dict[str, IntVector],
                 saturation: dict[str, Saturation], *, trace: bool) -> IntRun:
        for step in self.steps:
            node = step.node
            inputs = tuple(values[name] for name in node.inputs)
            codes, events = apply(step, inputs)
            values[node.name] = codes
            saturation[node.name] = events
        requested = self.model.outputs if self.selection is None else self.selection.requested
        # Build in request order so dict iteration preserves the requested output order.
        codes = {name: values[name] for name in requested}
        outputs = {name: tuple(value * self.model.scales[name] for value in values[name])
                   for name in requested}
        return IntRun(
            self.model.digest,
            MappingProxyType(codes),
            MappingProxyType(outputs),
            MappingProxyType(saturation),
            MappingProxyType(values) if trace else None,
            self.selected_outputs,
        )

    def run(self, inputs: Any, *, trace: bool = False) -> IntRun:
        values = {}
        saturation = {}
        bound = bind_inputs(self.model.inputs, inputs)
        active = None if self.selection is None else self.selection.active
        for name, vector in bound.items():
            if active is not None and name not in active:
                continue
            values[name], saturation[name] = encode(vector, self.model.scales[name])
        return self._execute(values, saturation, trace=trace)

    def run_codes(self, inputs: Any, *, trace: bool = False) -> IntRun:
        bound = _bind_codes(self.model, inputs)
        active = None if self.selection is None else self.selection.active
        saturation = {
            name: Saturation(len(value))
            for name, value in bound.items()
            if active is None or name in active
        }
        if active is not None:
            bound = {name: value for name, value in bound.items() if name in active}
        return self._execute(bound, saturation, trace=trace)

    def run_batch(self, inputs: Iterable[Any], *, trace: bool = False,
                  codes: bool = False) -> IntBatch:
        execute = self.run_codes if codes else self.run
        rows = tuple(execute(row, trace=trace) for row in inputs)
        evidence = self.model.signal_names if self.selection is None else tuple(
            name for name in self.model.signal_names if name in self.selection.active)
        merged = {key: Saturation() for key in evidence}
        for row in rows:
            for name, stats in row.saturation.items():
                merged[name] = merged[name].merge(stats)
        return IntBatch(self.model.digest, rows, MappingProxyType(merged),
                        self.selected_outputs)
