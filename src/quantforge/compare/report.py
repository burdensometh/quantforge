
"""Typed report (v1 absolute, v2 with optional relative errors) and compatibility."""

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
from .metrics import ErrorStats, check_floor

REPORT = "quantforge.comparison"
REPORT_VERSION = 2


@dataclass(frozen=True, slots=True)
class RelativeReport:
    errors: ErrorStats
    limit: float | None
    violated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "errors": self.errors.to_dict(),
            "limit": self.limit,
            "violated": self.violated,
        }

    @classmethod
    def from_dict(cls, value: Any, location: str,
                  denominators: int) -> RelativeReport:
        obj = fields(value, location, {"errors", "limit", "violated"})
        errors = ErrorStats.from_dict(obj["errors"], member(location, "errors"))
        if errors.values != denominators:
            fail("coverage", location, "relative and absolute denominators differ")
        limit = None if obj["limit"] is None else finite(obj["limit"], member(location, "limit"))
        if limit is not None and limit < 0:
            fail("limit", member(location, "limit"), "limit must be nonnegative")
        violated = boolean(obj["violated"], member(location, "violated"))
        expected = limit is not None and errors.maximum is not None and errors.maximum > limit
        if violated != expected:
            fail("limit", location, "violation flag disagrees with measured maximum and limit")
        return cls(errors, limit, violated)


@dataclass(frozen=True, slots=True)
class LayerReport:
    name: str
    width: int
    output: bool
    errors: ErrorStats
    saturation: Saturation
    limit: float | None
    violated: bool
    relative: RelativeReport | None = None

    def to_dict(self, *, version: int = 1) -> dict[str, Any]:
        result = {
            "id": self.name,
            "width": self.width,
            "output": self.output,
            "errors": self.errors.to_dict(),
            "saturation": self.saturation.to_dict(),
            "limit": self.limit,
            "violated": self.violated,
        }
        if version >= 2:
            if self.relative is None:
                fail("relative", self.name, "relative statistics are required in a v2 report")
            result["relative"] = self.relative.to_dict()
        return result

    @classmethod
    def from_dict(cls, value: Any, location: str, *, version: int = 1) -> LayerReport:
        required = {"id", "width", "output", "errors", "saturation", "limit", "violated"}
        if version >= 2:
            required.add("relative")
        obj = fields(value, location, required)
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
        relative = None
        if version >= 2:
            relative = RelativeReport.from_dict(obj["relative"], member(location, "relative"),
                                                errors.values)
        return cls(name, size, output, errors, saturation, limit, violated, relative)


@dataclass(frozen=True, slots=True)
class Report:
    graph_digest: str
    model_digest: str
    samples: int
    layers: tuple[LayerReport, ...]
    coverage: tuple[Coverage, ...] | None
    relative_floor: float | None = None

    @property
    def version(self) -> int:
        return 1 if self.relative_floor is None else REPORT_VERSION

    @property
    def digest(self) -> str:
        return content_digest(self.to_dict())

    @property
    def passed(self) -> bool:
        return self.samples > 0 and all(not layer.violated and
                                        (layer.relative is None or not layer.relative.violated)
                                        for layer in self.layers)

    @property
    def violations(self) -> tuple[str, ...]:
        return tuple(layer.name for layer in self.layers
                     if layer.violated or (layer.relative is not None and layer.relative.violated))

    def to_dict(self) -> dict[str, Any]:
        result = {
            "graph_digest": self.graph_digest,
            "model_digest": self.model_digest,
            "samples": self.samples,
            "passed": self.passed,
            "layers": [layer.to_dict(version=self.version) for layer in self.layers],
            "coverage": None if self.coverage is None else [item.to_dict() for item in self.coverage],
        }
        if self.version >= 2:
            result["relative_floor"] = self.relative_floor
        return result

    @classmethod
    def from_dict(cls, value: Any, *, version: int = 1) -> Report:
        location = "comparison"
        required = {"graph_digest", "model_digest", "samples", "passed", "layers", "coverage"}
        if version >= 2:
            required.add("relative_floor")
        obj = fields(value, location, required)
        graph = digest_text(obj["graph_digest"], member(location, "graph_digest"))
        model = digest_text(obj["model_digest"], member(location, "model_digest"))
        samples = integer(obj["samples"], member(location, "samples"), minimum=0)
        layers_path = member(location, "layers")
        raw_layers = array(obj["layers"], layers_path, minimum=1)
        layers = tuple(LayerReport.from_dict(entry, member(layers_path, index), version=version)
                       for index, entry in enumerate(raw_layers))
        unique(tuple(layer.name for layer in layers), layers_path)
        if any(layer.errors.values != layer.width * samples for layer in layers):
            fail("coverage", layers_path, "layer denominator disagrees with report samples")
        if not any(layer.output for layer in layers):
            fail("coverage", layers_path, "report has no output signal")
        relative_floor = None
        if version >= 2:
            relative_floor = check_floor(obj["relative_floor"],
                                         member(location, "relative_floor"))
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
        result = cls(graph, model, samples, layers, coverage, relative_floor)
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

    @property
    def relative_limits(self) -> dict[str, float]:
        return {layer.name: layer.relative.limit for layer in self.layers
                if layer.relative is not None and layer.relative.limit is not None}


def load_report(path: str | Path, model: IntModel | None = None) -> Report:
    env = read_envelope(path, REPORT, max_version=REPORT_VERSION)
    report = Report.from_dict(env.payload, version=env.version)
    if report.version != env.version:
        fail("canonical-form", str(path), "report schema disagrees with the envelope version")
    if report.digest != env.digest:
        fail("canonical-form", str(path), "report requires canonical numeric values")
    if model is not None:
        report.check_model(model)
    return report


def save_report(path: str | Path, report: Report, *, hook: WriteHook | None = None) -> str:
    return write_envelope(path, REPORT, report.to_dict(), hook=hook, version=report.version)
