
"""Typed v1 report and compatibility with frozen model and calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..calibrate import Calibration
from ..calibrate.coverage import Coverage, project
from ..graph.contracts import array, boolean, content_digest, digest_text, fail
from ..graph.contracts import fields, finite, identifier, integer, member, unique
from ..graph.model import Graph
from ..graph.tensor import width
from ..kernel import Saturation
from ..portable.execution import read_saturation
from ..portable.io import WriteHook, read_envelope, write_envelope
from ..quant import IntModel
from .metrics import ErrorStats

REPORT = "quantforge.comparison"


@dataclass(frozen=True, slots=True)
class Evidence:
    """Provenance tying a report to one calibration and one ordered feed."""

    calibration_digest: str
    evaluation_prefix: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration_digest": self.calibration_digest,
            "evaluation_prefix": self.evaluation_prefix,
        }

    @classmethod
    def from_dict(cls, value: Any, location: str) -> Evidence:
        obj = fields(value, location, {"calibration_digest", "evaluation_prefix"})
        calibration = digest_text(obj["calibration_digest"],
                                  member(location, "calibration_digest"))
        prefix = digest_text(obj["evaluation_prefix"], member(location, "evaluation_prefix"))
        return cls(calibration, prefix)


@dataclass(frozen=True, slots=True)
class LayerReport:
    name: str
    width: int
    output: bool
    errors: ErrorStats
    saturation: Saturation
    limit: float | None
    violated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.name,
            "width": self.width,
            "output": self.output,
            "errors": self.errors.to_dict(),
            "saturation": self.saturation.to_dict(),
            "limit": self.limit,
            "violated": self.violated,
        }

    @classmethod
    def from_dict(cls, value: Any, location: str) -> LayerReport:
        obj = fields(value, location, {"id", "width", "output", "errors", "saturation",
                                       "limit", "violated"})
        name = identifier(obj["id"], member(location, "id"))
        size = width(obj["width"], member(location, "width"))
        output = boolean(obj["output"], member(location, "output"))
        errors = ErrorStats.from_dict(obj["errors"], member(location, "errors"))
        saturation = read_saturation(obj["saturation"], member(location, "saturation"))
        limit = None if obj["limit"] is None else finite(obj["limit"], member(location, "limit"))
        if limit is not None and limit < 0:
            fail("limit", member(location, "limit"), "limit must be nonnegative")
        violated = boolean(obj["violated"], member(location, "violated"))
        expected = limit is not None and errors.maximum is not None and errors.maximum > limit
        if violated != expected:
            fail("limit", location, "violation flag disagrees with measured maximum and limit")
        if errors.values != saturation.values:
            fail("coverage", location, "error and saturation denominators differ")
        return cls(name, size, output, errors, saturation, limit, violated)


@dataclass(frozen=True, slots=True)
class Report:
    graph_digest: str
    model_digest: str
    samples: int
    layers: tuple[LayerReport, ...]
    coverage: tuple[Coverage, ...] | None
    evidence: Evidence | None

    @property
    def digest(self) -> str:
        return content_digest(self.to_dict())

    @property
    def passed(self) -> bool:
        return self.samples > 0 and all(not layer.violated for layer in self.layers)

    @property
    def violations(self) -> tuple[str, ...]:
        return tuple(layer.name for layer in self.layers if layer.violated)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_digest": self.graph_digest,
            "model_digest": self.model_digest,
            "samples": self.samples,
            "passed": self.passed,
            "layers": [layer.to_dict() for layer in self.layers],
            "coverage": None if self.coverage is None else [item.to_dict() for item in self.coverage],
            "evidence": None if self.evidence is None else self.evidence.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Any) -> Report:
        location = "comparison"
        obj = fields(value, location, {"graph_digest", "model_digest", "samples", "passed",
                                       "layers", "coverage", "evidence"})
        graph = digest_text(obj["graph_digest"], member(location, "graph_digest"))
        model = digest_text(obj["model_digest"], member(location, "model_digest"))
        samples = integer(obj["samples"], member(location, "samples"), minimum=0)
        layers_path = member(location, "layers")
        raw_layers = array(obj["layers"], layers_path, minimum=1)
        layers = tuple(LayerReport.from_dict(entry, member(layers_path, index))
                       for index, entry in enumerate(raw_layers))
        unique(tuple(layer.name for layer in layers), layers_path)
        if any(layer.errors.values != layer.width * samples for layer in layers):
            fail("coverage", layers_path, "layer denominator disagrees with report samples")
        if not any(layer.output for layer in layers):
            fail("coverage", layers_path, "report has no output signal")
        coverage = None
        if obj["coverage"] is not None:
            coverage_path = member(location, "coverage")
            raw_coverage = array(obj["coverage"], coverage_path, length=len(layers))
            coverage = tuple(Coverage.from_dict(entry, member(coverage_path, index))
                             for index, entry in enumerate(raw_coverage))
            for layer, item in zip(layers, coverage, strict=True):
                if (item.signal, item.width, item.output) != (layer.name, layer.width, layer.output):
                    fail("coverage", coverage_path, "comparison and calibration signal layouts differ")
            if len({entry.samples for entry in coverage}) != 1:
                fail("coverage", coverage_path, "calibration row counts differ")
        evidence = None
        if obj["evidence"] is not None:
            evidence = Evidence.from_dict(obj["evidence"], member(location, "evidence"))
            if samples == 0:
                fail("evidence", location, "evidence requires at least one evaluated sample")
            if coverage is None:
                fail("evidence", location, "evidence requires calibration coverage")
        result = cls(graph, model, samples, layers, coverage, evidence)
        if boolean(obj["passed"], member(location, "passed")) != result.passed:
            fail("verdict", location, "pass flag disagrees with report evidence")
        return result

    def check_model(self, model: IntModel) -> None:
        if self.model_digest != model.digest or self.graph_digest != model.graph_digest:
            fail("model-identity", "comparison", "report belongs to a different model")
        expected = tuple((name, size, name in model.outputs) for name, size in model.widths.items())
        actual = tuple((layer.name, layer.width, layer.output) for layer in self.layers)
        if actual != expected:
            fail("coverage", "comparison.layers", "layer layout differs from model")

    def check_coverage(self, graph: Graph, stats: Calibration, model: IntModel) -> None:
        self.check_model(model)
        if model.calibration_digest != stats.digest:
            fail("calibration-identity", "comparison", "statistics are not the model's frozen source")
        if self.coverage is None:
            fail("coverage", "comparison", "report did not record calibration coverage")
        if self.coverage != project(graph, stats):
            fail("coverage", "comparison", "report coverage differs from calibration")

    def check_gate(self, model: IntModel, stats: Calibration, evaluation_prefix: str) -> None:
        """Release-time precision gate for a candidate integer package.

        Passes only when the report itself passed and its provenance names the
        candidate package, its calibration generation and this exact ordered
        evaluation feed. Reports without provenance are readable but never
        release a package.
        """
        self.check_model(model)
        if self.evidence is None:
            fail("provenance", "gate", "report carries no calibration or evaluation source")
        if model.calibration_digest != stats.digest:
            fail("calibration-identity", "gate", "statistics did not compile the candidate package")
        if self.evidence.calibration_digest != model.calibration_digest:
            fail("provenance", "gate", "report belongs to a different calibration generation")
        if self.evidence.evaluation_prefix != evaluation_prefix:
            fail("provenance", "gate", "report evaluated a different ordered input feed")
        if not self.passed:
            fail("precision-limit", "gate", "report does not pass its precision limits")


def load_report(path: str | Path, model: IntModel | None = None) -> Report:
    env = read_envelope(path, REPORT)
    report = Report.from_dict(env.payload)
    if report.digest != env.digest:
        fail("canonical-form", str(path), "report requires canonical numeric values")
    if model is not None:
        report.check_model(model)
    return report


def save_report(path: str | Path, report: Report, *, hook: WriteHook | None = None) -> str:
    return write_envelope(path, REPORT, report.to_dict(), hook=hook)
