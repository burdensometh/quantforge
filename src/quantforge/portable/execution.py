
"""Portable v1 results with integer values and per-signal saturation totals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from ..graph.contracts import array, content_digest, digest_text, exact_keys, fail
from ..graph.contracts import fields, finite, identifier, integer, member, unique
from ..graph.tensor import IntVector, Vector
from ..kernel import IntBatch, IntRun, Saturation
from ..quant import IntModel
from ..quant.numeric import QMIN, QMAX
from .io import WriteHook, read_envelope, write_envelope

RESULT = "quantforge.execution"


def read_saturation(value: Any, location: str) -> Saturation:
    obj = fields(value, location, {"values", "below", "above"})
    values = integer(obj["values"], member(location, "values"), minimum=0)
    below = integer(obj["below"], member(location, "below"), minimum=0, maximum=values)
    above = integer(obj["above"], member(location, "above"), minimum=0, maximum=values-below)
    return Saturation(values, below, above)


@dataclass(frozen=True, slots=True)
class ResultRow:
    codes: Mapping[str, IntVector]
    outputs: Mapping[str, Vector]

    def to_dict(self, order: tuple[str, ...] = ()) -> dict[str, Any]:
        names = order if order else tuple(self.codes)
        return {
            "codes": {name: list(self.codes[name]) for name in names},
            "outputs": {name: list(self.outputs[name]) for name in names},
        }

    @classmethod
    def from_dict(cls, value: Any, location: str,
                  order: tuple[str, ...] = ()) -> ResultRow:
        obj = fields(value, location, {"codes", "outputs"})
        if not isinstance(obj["codes"], dict) or not isinstance(obj["outputs"], dict):
            fail("type", location, "expected named output code and value objects")
        keys = set(obj["codes"])
        if not keys:
            fail("output", location, "at least one output is required")
        exact_keys(obj["outputs"], keys, f"{location}.outputs")
        # Canonical JSON sorts object keys, so reorder to the declared selection
        # (or the model output order) before comparing or materializing the row.
        names = order if order else tuple(obj["codes"])
        if set(names) != keys:
            missing = sorted(keys.difference(names))
            extra = sorted(set(names).difference(keys))
            fail("coverage", location, f"missing={missing}, extra={extra}")
        codes = {}
        outputs = {}
        for name in names:
            identifier(name, location)
            code_path = f"{location}.codes.{name}"
            output_path = f"{location}.outputs.{name}"
            raw_codes = array(obj["codes"][name], code_path, minimum=1)
            raw_outputs = array(obj["outputs"][name], output_path, length=len(raw_codes))
            codes[name] = tuple(integer(item, member(code_path, index),
                                        minimum=QMIN, maximum=QMAX)
                                for index, item in enumerate(raw_codes))
            outputs[name] = tuple(finite(item, member(output_path, index))
                                  for index, item in enumerate(raw_outputs))
        return cls(MappingProxyType(codes), MappingProxyType(outputs))

    @classmethod
    def from_run(cls, row: IntRun) -> ResultRow:
        return cls(row.codes, row.outputs)

    def check_model(self, model: IntModel, outputs: tuple[str, ...], location: str, *,
                    enforce_order: bool = False) -> None:
        exact_keys(dict(self.codes), set(outputs), f"{location}.codes")
        if enforce_order and tuple(self.codes) != outputs:
            fail("selection", location, "row outputs must follow the requested output order")
        for name in outputs:
            codes = self.codes[name]
            measured = self.outputs[name]
            if len(codes) != model.widths[name]:
                fail("width", location, name)
            expected = tuple(item * model.scales[name] for item in codes)
            if measured != expected:
                fail("dequantization", f"{location}.{name}", "values disagree with integer codes")


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    model_digest: str
    rows: tuple[ResultRow, ...]
    saturation: Mapping[str, Saturation]
    # Empty tuple means a full-graph v1 run; otherwise the requested outputs
    # in request order. Full-graph records keep the original v1 payload shape.
    selected_outputs: tuple[str, ...] = ()

    @property
    def digest(self) -> str:
        return content_digest(self.to_dict())

    @property
    def reduced(self) -> bool:
        return bool(self.selected_outputs)

    def to_dict(self) -> dict[str, Any]:
        document = {
            "model_digest": self.model_digest,
            "samples": len(self.rows),
            "rows": [row.to_dict(self.selected_outputs) for row in self.rows],
            "saturation": {name: item.to_dict() for name, item in self.saturation.items()},
        }
        if self.selected_outputs:
            document["selected_outputs"] = list(self.selected_outputs)
        return document

    @classmethod
    def from_batch(cls, batch: IntBatch) -> ExecutionRecord:
        if any(row.model_digest != batch.model_digest for row in batch.rows):
            fail("model-identity", "execution", "batch contains mixed models")
        if any(row.selected_outputs != batch.selected_outputs for row in batch.rows):
            fail("selection", "execution", "batch contains mixed output selections")
        return cls(batch.model_digest, tuple(ResultRow.from_run(row) for row in batch.rows),
                   batch.saturation, batch.selected_outputs)

    @classmethod
    def from_dict(cls, value: Any, location: str = "execution") -> ExecutionRecord:
        obj = fields(value, location, {"model_digest", "samples", "rows", "saturation"},
                     {"selected_outputs"})
        model_digest = digest_text(obj["model_digest"], f"{location}.model_digest")
        samples = integer(obj["samples"], f"{location}.samples", minimum=0)
        selected = ()
        if "selected_outputs" in obj:
            raw_selected = array(obj["selected_outputs"],
                                 f"{location}.selected_outputs", minimum=1)
            selected = tuple(identifier(item, member(f"{location}.selected_outputs", index))
                             for index, item in enumerate(raw_selected))
            unique(selected, f"{location}.selected_outputs")
        rows_path = f"{location}.rows"
        raw_rows = array(obj["rows"], rows_path, length=samples)
        # Canonical JSON sorts object keys; without a stored selection the row
        # order is re-established by the caller against the model outputs.
        parse_order = selected if selected else tuple(raw_rows[0]["codes"]) if raw_rows else ()
        rows = tuple(ResultRow.from_dict(item, member(rows_path, index), parse_order)
                     for index, item in enumerate(raw_rows))
        if not isinstance(obj["saturation"], dict):
            fail("type", f"{location}.saturation", "expected named counters")
        saturation = {
            identifier(name, f"{location}.saturation"): read_saturation(
                entry, f"{location}.saturation.{name}")
            for name, entry in obj["saturation"].items()
        }
        if not saturation or any((stats.values == 0) != (not samples)
                                 for stats in saturation.values()):
            fail("coverage", f"{location}.saturation", "counters disagree with row count")
        if not selected:
            for index, row in enumerate(rows):
                for name, output in row.codes.items():
                    stats = saturation.get(name)
                    if stats is None or stats.values != samples * len(output):
                        fail("coverage", member(rows_path, index),
                             f"{name} counter has wrong coverage")
        return cls(model_digest, rows, MappingProxyType(saturation), selected)

    def check_model(self, model: IntModel) -> None:
        if self.model_digest != model.digest:
            fail("model-identity", "execution", "record belongs to a different model")
        outputs = self.selected_outputs if self.selected_outputs else model.outputs
        if self.selected_outputs:
            declared = set(model.outputs)
            for name in self.selected_outputs:
                if name not in declared:
                    fail("selection", "execution.selected_outputs",
                         f"{name} is not a declared output")
            for index, row in enumerate(self.rows):
                if tuple(row.codes) != outputs:
                    fail("selection", member("execution.rows", index),
                         "row outputs must follow selected_outputs order")
        expected_evidence = self._covered_signals(model, outputs)
        exact_keys(dict(self.saturation), set(expected_evidence),
                   "execution.saturation")
        for name in expected_evidence:
            if self.saturation[name].values != model.widths[name] * len(self.rows):
                fail("coverage", f"execution.saturation.{name}", "invalid saturation denominator")
        for index, row in enumerate(self.rows):
            # Key membership, widths and dequantization; order is enforced above
            # only for reduced records that carry an explicit output order.
            row.check_model(model, outputs, member("execution.rows", index),
                            enforce_order=bool(self.selected_outputs))

    def _covered_signals(self, model: IntModel,
                         outputs: tuple[str, ...]) -> tuple[str, ...]:
        if not self.selected_outputs:
            return tuple(model.widths)
        producers = {node.name: node for node in model.nodes}
        seen: set[str] = set()
        pending = list(outputs)
        while pending:
            name = pending.pop()
            if name not in seen:
                seen.add(name)
                producer = producers.get(name)
                if producer is not None:
                    pending.extend(producer.inputs)
        return tuple(name for name in model.signal_names if name in seen)


def save_execution(path: str | Path, record: ExecutionRecord, *,
                   hook: WriteHook | None = None) -> str:
    return write_envelope(path, RESULT, record.to_dict(), hook=hook)


def load_execution(path: str | Path, model: IntModel | None = None) -> ExecutionRecord:
    item = read_envelope(path, RESULT)
    record = ExecutionRecord.from_dict(item.payload)
    if item.digest != record.digest:
        fail("canonical-form", str(path), "execution requires canonical numeric values")
    if model is not None:
        record.check_model(model)
    return record
