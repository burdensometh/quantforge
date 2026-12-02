
"""Native integer runner with optional intermediate traces."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from ..graph.contracts import fail, integer
from ..graph.execute import bind_inputs
from ..graph.tensor import IntVector, Vector
from ..quant import IntModel, prepare
from ..quant.numeric import QMAX, QMIN
from .evidence import RoundingCounts, RoundingEvidence, RoundingRecorder, merge_row_rounding
from .ops import Saturation, apply, encode


@dataclass(frozen=True, slots=True)
class IntRun:
    model_digest: str
    codes: Mapping[str, IntVector]
    outputs: Mapping[str, Vector]
    saturation: Mapping[str, Saturation]
    trace: Mapping[str, IntVector] | None
    rounding: Mapping[str, RoundingCounts] | None = None

    @property
    def evidence(self) -> Mapping[str, RoundingCounts] | None:
        """Alias for the per-row rounding evidence map."""
        return self.rounding


@dataclass(frozen=True, slots=True)
class IntBatch:
    model_digest: str
    rows: tuple[IntRun, ...]
    saturation: Mapping[str, Saturation]
    rounding: RoundingEvidence | None = None

    @property
    def samples(self) -> int:
        return len(self.rows)

    @property
    def evidence(self) -> RoundingEvidence | None:
        """Alias for the aggregated batch rounding evidence."""
        return self.rounding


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
    def __init__(self, model: IntModel) -> None:
        self.model = model
        self.plan = prepare(model)

    def _execute(self, values: dict[str, IntVector],
                 saturation: dict[str, Saturation], *, trace: bool,
                 recorder: RoundingRecorder | None = None) -> IntRun:
        for step in self.plan.steps:
            node = step.node
            inputs = tuple(values[name] for name in node.inputs)
            codes, events = apply(step, inputs, recorder=recorder)
            values[node.name] = codes
            saturation[node.name] = events
        codes = {name: values[name] for name in self.model.outputs}
        outputs = {name: tuple(value * self.model.scales[name] for value in values[name])
                   for name in self.model.outputs}
        return IntRun(
            self.model.digest,
            MappingProxyType(codes),
            MappingProxyType(outputs),
            MappingProxyType(saturation),
            MappingProxyType(values) if trace else None,
            recorder.snapshot() if recorder is not None else None,
        )

    def run(self, inputs: Any, *, trace: bool = False,
            evidence: bool = False, rounding_evidence: bool = False) -> IntRun:
        collect = evidence or rounding_evidence
        values = {}
        saturation = {}
        recorder = RoundingRecorder(self.model.signal_names) if collect else None
        bound = bind_inputs(self.model.inputs, inputs)
        for name, vector in bound.items():
            values[name], saturation[name] = encode(
                vector, self.model.scales[name], recorder=recorder, signal=name)
        return self._execute(values, saturation, trace=trace, recorder=recorder)

    def run_codes(self, inputs: Any, *, trace: bool = False,
                  evidence: bool = False, rounding_evidence: bool = False) -> IntRun:
        collect = evidence or rounding_evidence
        bound = _bind_codes(self.model, inputs)
        saturation = {name: Saturation(len(value)) for name, value in bound.items()}
        # Pre-encoded inputs are not rounded here: the recorder keeps zero
        # counts for input signals while node conversions are still recorded.
        recorder = RoundingRecorder(self.model.signal_names) if collect else None
        return self._execute(bound, saturation, trace=trace, recorder=recorder)

    def run_batch(self, inputs: Iterable[Any], *, trace: bool = False,
                  codes: bool = False, evidence: bool = False,
                  rounding_evidence: bool = False) -> IntBatch:
        collect = evidence or rounding_evidence
        execute = self.run_codes if codes else self.run
        rows = tuple(execute(row, trace=trace, evidence=collect) for row in inputs)
        merged = {key: Saturation() for key in self.model.signal_names}
        for row in rows:
            for name, item in row.saturation.items():
                merged[name] = merged[name].merge(item)
        rounding = (merge_row_rounding(
            (row.rounding for row in rows if row.rounding is not None),
            self.model.signal_names) if collect else None)
        return IntBatch(self.model.digest, rows, MappingProxyType(merged), rounding)
