
"""Typed v1 report and compatibility with frozen model and calibration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..calibrate import Calibration
from ..calibrate.coverage import Coverage, project
from ..calibrate.weights import validate_quantile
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
class ReportWeighting:
    """Weight evidence for a comparison stream.

    ``quantile`` is the calibration level when the report was produced against
    a weighted frozen calibration; it is ``None`` for a feed that merely
    carries weights without a weighted calibration.
    """

    quantile: float | None
    total_weight: int
    rows: int
    weight_prefix: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantile": self.quantile,
            "total_weight": self.total_weight,
            "rows": self.rows,
            "weight_prefix": self.weight_prefix,
        }

    @classmethod
    def from_dict(cls, value: Any, location: str) -> ReportWeighting:
        obj = fields(value, location, {"quantile", "total_weight", "rows", "weight_prefix"})
        quantile = None if obj["quantile"] is None else validate_quantile(
            obj["quantile"], member(location, "quantile"))
        total_weight = integer(obj["total_weight"], member(location, "total_weight"), minimum=0)
        rows = integer(obj["rows"], member(location, "rows"), minimum=0)
        weight_prefix = digest_text(obj["weight_prefix"], member(location, "weight_prefix"))
        return cls(quantile, total_weight, rows, weight_prefix)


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
        return cls(name, size, output, errors, saturation, limit, violated)


@dataclass(frozen=True, slots=True)
class Report:
    graph_digest: str
    model_digest: str
    samples: int
    layers: tuple[LayerReport, ...]
    coverage: tuple[Coverage, ...] | None
    weighting: ReportWeighting | None = None

    @property
    def digest(self) -> str:
        return content_digest(self.to_dict())

    @property
    def passed(self) -> bool:
        return (self.samples > 0
                and (self.weighting is None or self.weighting.total_weight > 0)
                and all(not layer.violated for layer in self.layers))

    @property
    def violations(self) -> tuple[str, ...]:
        return tuple(layer.name for layer in self.layers if layer.violated)

    def to_dict(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "graph_digest": self.graph_digest,
            "model_digest": self.model_digest,
            "samples": self.samples,
            "passed": self.passed,
            "layers": [layer.to_dict() for layer in self.layers],
            "coverage": None if self.coverage is None else [item.to_dict() for item in self.coverage],
        }
        if self.weighting is not None:
            document["weighting"] = self.weighting.to_dict()
        return document

    @classmethod
    def from_dict(cls, value: Any) -> Report:
        location = "comparison"
        obj = fields(value, location, {"graph_digest", "model_digest", "samples", "passed",
                                       "layers", "coverage"}, {"weighting"})
        graph = digest_text(obj["graph_digest"], member(location, "graph_digest"))
        model = digest_text(obj["model_digest"], member(location, "model_digest"))
        samples = integer(obj["samples"], member(location, "samples"), minimum=0)
        layers_path = member(location, "layers")
        raw_layers = array(obj["layers"], layers_path, minimum=1)
        layers = tuple(LayerReport.from_dict(entry, member(layers_path, index))
                       for index, entry in enumerate(raw_layers))
        unique(tuple(layer.name for layer in layers), layers_path)
        weighting = None
        if obj.get("weighting") is not None:
            weighting = ReportWeighting.from_dict(obj["weighting"], member(location, "weighting"))
            if weighting.rows != samples:
                fail("coverage", member(location, "weighting"),
                     "weighting row count disagrees with report samples")
        if weighting is None:
            for layer in layers:
                if layer.errors.values != layer.width * samples:
                    fail("coverage", layers_path, "layer denominator disagrees with report samples")
                if layer.errors.values != layer.saturation.values:
                    fail("coverage", layers_path,
                         "error and saturation denominators differ")
        else:
            for layer in layers:
                if layer.saturation.values != layer.width * samples:
                    fail("coverage", layers_path,
                         "saturation denominator disagrees with report samples")
                expected_weighted = layer.width * weighting.total_weight
                if layer.errors.values != expected_weighted:
                    fail("coverage", layers_path,
                         "weighted error denominator disagrees with sample weights")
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
        result = cls(graph, model, samples, layers, coverage, weighting)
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
