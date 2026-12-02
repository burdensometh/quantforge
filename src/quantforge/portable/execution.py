
"""Portable v1 results with integer values and per-signal saturation totals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from ..graph.contracts import array, content_digest, digest_text, exact_keys, fail
from ..graph.contracts import fields, finite, identifier, integer, member
from ..graph.tensor import IntVector, Vector
from ..kernel import IntBatch, IntRun, Saturation
from ..kernel.evidence import RoundingEvidence
from ..quant import IntModel
from ..quant.numeric import QMIN, QMAX
from .io import WriteHook, read_envelope, write_envelope

RESULT = "quantforge.execution"

#: Optional payload sections introduced after the frozen v1 execution format.
#: Old records lack these keys and are still read; the missing names are
#: reported through :attr:`ExecutionRecord.missing_sections`.
EVIDENCE_SECTION = "rounding"
LEGACY_EVIDENCE_SECTION = "evidence"


def read_saturation(value: Any, location: str) -> Saturation:
    obj = fields(value, location, {"values", "below", "above"})
    values = integer(obj["values"], member(location, "values"), minimum=0)
    below = integer(obj["below"], member(location, "below"), minimum=0, maximum=values)
    above = integer(obj["above"], member(location, "above"), minimum=0, maximum=values-below)
    return Saturation(values, below, above)


def _looks_like_counts(entry: Any) -> bool:
    return isinstance(entry, dict) and any(
        key in entry for key in ("roundings", "total", "events", "exact", "integer"))


def read_rounding_evidence(value: Any, location: str) -> RoundingEvidence:
    """Decode an optional rounding-evidence section.

    The canonical section is a map of signal name -> rounding counters.  A
    compatible ``evidence`` wrapper may instead nest that map under
    ``rounding`` (and may carry a separate ``saturation`` summary).
    """
    if (isinstance(value, dict) and "rounding" in value
            and isinstance(value["rounding"], dict)
            and value["rounding"]
            and all(_looks_like_counts(entry) for entry in value["rounding"].values())):
        return RoundingEvidence.from_dict(value["rounding"], member(location, "rounding"))
    return RoundingEvidence.from_dict(value, location)


@dataclass(frozen=True, slots=True)
class ResultRow:
    codes: Mapping[str, IntVector]
    outputs: Mapping[str, Vector]

    def to_dict(self) -> dict[str, Any]:
        return {
            "codes": {name: list(code) for name, code in self.codes.items()},
            "outputs": {name: list(output) for name, output in self.outputs.items()},
        }

    @classmethod
    def from_dict(cls, value: Any, location: str) -> ResultRow:
        obj = fields(value, location, {"codes", "outputs"})
        if not isinstance(obj["codes"], dict) or not isinstance(obj["outputs"], dict):
            fail("type", location, "expected named output code and value objects")
        keys = set(obj["codes"])
        if not keys:
            fail("output", location, "at least one output is required")
        exact_keys(obj["outputs"], keys, f"{location}.outputs")
        codes = {}
        outputs = {}
        for name in obj["codes"]:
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

    def check_model(self, model: IntModel, location: str) -> None:
        exact_keys(dict(self.codes), set(model.outputs), f"{location}.codes")
        for name in model.outputs:
            codes = self.codes[name]
            outputs = self.outputs[name]
            if len(codes) != model.widths[name]:
                fail("width", location, name)
            expected = tuple(item * model.scales[name] for item in codes)
            if outputs != expected:
                fail("dequantization", f"{location}.{name}", "values disagree with integer codes")


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    model_digest: str
    rows: tuple[ResultRow, ...]
    saturation: Mapping[str, Saturation]
    rounding: RoundingEvidence | None = None

    @property
    def digest(self) -> str:
        return content_digest(self.to_dict())

    @property
    def evidence(self) -> RoundingEvidence | None:
        """Alias for the optional per-signal rounding evidence."""
        return self.rounding

    @property
    def rounding_evidence(self) -> RoundingEvidence | None:
        """Long-name alias for :attr:`rounding`."""
        return self.rounding

    @property
    def missing_sections(self) -> tuple[str, ...]:
        """Names of optional evidence sections absent from this record.

        Records written by versions before rounding evidence existed return
        ``("rounding",)`` so callers can annotate the missing item instead of
        failing to read the historical execution.
        """
        return () if self.rounding is not None else (EVIDENCE_SECTION,)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_digest": self.model_digest,
            "samples": len(self.rows),
            "rows": [row.to_dict() for row in self.rows],
            "saturation": {name: item.to_dict() for name, item in self.saturation.items()},
        }
        # The section is omitted entirely when no evidence was collected so
        # default runs keep the exact frozen v1 execution payload shape.
        if self.rounding is not None:
            payload[EVIDENCE_SECTION] = self.rounding.to_dict()
        return payload

    @classmethod
    def from_batch(cls, batch: IntBatch) -> ExecutionRecord:
        if any(row.model_digest != batch.model_digest for row in batch.rows):
            fail("model-identity", "execution", "batch contains mixed models")
        return cls(batch.model_digest, tuple(ResultRow.from_run(row) for row in batch.rows),
                   batch.saturation, batch.rounding)

    @classmethod
    def from_dict(cls, value: Any, location: str = "execution") -> ExecutionRecord:
        obj = fields(value, location, {"model_digest", "samples", "rows", "saturation"},
                     optional={EVIDENCE_SECTION, LEGACY_EVIDENCE_SECTION})
        model_digest = digest_text(obj["model_digest"], f"{location}.model_digest")
        samples = integer(obj["samples"], f"{location}.samples", minimum=0)
        rows_path = f"{location}.rows"
        raw_rows = array(obj["rows"], rows_path, length=samples)
        rows = tuple(ResultRow.from_dict(item, member(rows_path, index))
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
        for index, row in enumerate(rows):
            for name, output in row.codes.items():
                stats = saturation.get(name)
                if stats is None or stats.values != samples * len(output):
                    fail("coverage", member(rows_path, index), f"{name} counter has wrong coverage")
        rounding = None
        if obj.get(EVIDENCE_SECTION) is not None:
            rounding = read_rounding_evidence(obj[EVIDENCE_SECTION],
                                              f"{location}.{EVIDENCE_SECTION}")
        if obj.get(LEGACY_EVIDENCE_SECTION) is not None:
            legacy = read_rounding_evidence(obj[LEGACY_EVIDENCE_SECTION],
                                           f"{location}.{LEGACY_EVIDENCE_SECTION}")
            if rounding is not None and rounding.to_dict() != legacy.to_dict():
                fail("coverage", location, "rounding and evidence sections disagree")
            rounding = legacy
        return cls(model_digest, rows, MappingProxyType(saturation), rounding)

    def check_model(self, model: IntModel) -> None:
        if self.model_digest != model.digest:
            fail("model-identity", "execution", "record belongs to a different model")
        exact_keys(dict(self.saturation), set(model.widths), "execution.saturation")
        for name, size in model.widths.items():
            if self.saturation[name].values != size * len(self.rows):
                fail("coverage", f"execution.saturation.{name}", "invalid saturation denominator")
        for index, row in enumerate(self.rows):
            row.check_model(model, member("execution.rows", index))
        if self.rounding is not None:
            self.rounding.check_model(model, len(self.rows))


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
