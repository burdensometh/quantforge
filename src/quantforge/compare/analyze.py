
"""Compare source and integer traces and verify the integer reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ..calibrate import Calibration
from ..calibrate.coverage import project
from ..graph.contracts import fail, finite
from ..graph.model import Graph
from ..kernel import Runner, Saturation
from ..quant import IntModel
from .metrics import ErrorBuffer
from .reference import float_reference, integer_reference
from .report import LayerReport, Report


def check_pair(graph: Graph, model: IntModel) -> None:
    if graph.digest != model.graph_digest:
        fail("graph-identity", "comparison", "integer model belongs to a different graph")
    if graph.inputs != model.inputs or graph.outputs != model.outputs or graph.widths != model.widths:
        fail("shape", "comparison", "graph and integer model declare different endpoints")
    expected = tuple((node.name, node.op, node.inputs) for node in graph.nodes)
    actual = tuple((node.name, node.op, node.inputs) for node in model.nodes)
    if expected != actual:
        fail("topology", "comparison", "integer model diverges from source topology")


def _validate_limits(limits: Mapping[str, float], graph: Graph) -> dict[str, float]:
    result = {}
    for name, value in limits.items():
        if name not in graph.widths:
            fail("reference", "limits", f"unknown signal {name}")
        limit = finite(value, f"limits.{name}")
        if limit < 0:
            fail("limit", f"limits.{name}", "limit must be nonnegative")
        result[name] = limit
    return result


def _fallback_layers(model: IntModel) -> tuple[str, ...]:
    return tuple(node.name for node in model.nodes
                 if node.dense is not None and node.dense.fallback is not None)


def select_fallback(graph: Graph, model: IntModel, report: Report) -> tuple[str, ...]:
    """Choose Dense layers to run in floating point from matching evaluation results.

    The report must have been measured on this exact candidate integer model.
    Only Dense layers whose maximum absolute error exceeds their own limit are
    selected; violations at other signals cannot be repaired by this fallback.
    """
    check_pair(graph, model)
    if report.model_digest != model.digest or report.graph_digest != graph.digest:
        fail("model-identity", "fallback", "evaluation results did not measure this model")
    report.check_model(model)
    violated = set(report.violations)
    return tuple(node.name for node in graph.nodes
                 if node.op == "dense" and node.name in violated)


def compare(graph: Graph, model: IntModel, samples: Iterable[Any], *,
            limits: Mapping[str, float] | None = None, calibration: Calibration | None = None) -> Report:
    check_pair(graph, model)
    budgets = _validate_limits(limits or {}, graph)
    coverage = None
    if calibration is not None:
        if calibration.digest != model.calibration_digest:
            fail("calibration-identity", "comparison", "selected statistics did not compile the model")
        coverage = project(graph, calibration)
    runner = Runner(model)
    fallback = set(_fallback_layers(model))
    names = model.signal_names
    errors = {name: ErrorBuffer() for name in names}
    saturation = {name: Saturation() for name in names}
    samples_seen = 0
    for sample in samples:
        floated = float_reference(graph, sample)
        integer = runner.run(sample, trace=True)
        assert integer.trace is not None
        for name in names:
            scaled = tuple(value * model.scales[name] for value in integer.trace[name])
            errors[name].add(floated[name], scaled, f"comparison.{name}")
            saturation[name] = saturation[name].merge(integer.saturation[name])
        samples_seen += 1
    layers = []
    for name in names:
        metrics = errors[name].finish()
        limit = budgets.get(name)
        violation = limit is not None and metrics.maximum is not None and metrics.maximum > limit
        layers.append(LayerReport(name, graph.widths[name], name in graph.outputs,
                                  metrics, saturation[name], limit, violation,
                                  name in fallback))
    return Report(graph.digest, model.digest, samples_seen, tuple(layers), coverage)


@dataclass(frozen=True, slots=True)
class IntegerMismatch:
    layer: str
    sample: int
    expected: tuple[int, ...]
    actual: tuple[int, ...]
    expected_clips: tuple[int, int]
    actual_clips: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "sample": self.sample,
            "expected": list(self.expected),
            "actual": list(self.actual),
            "expected_clips": list(self.expected_clips),
            "actual_clips": list(self.actual_clips),
        }


@dataclass(frozen=True, slots=True)
class IntegerAudit:
    model_digest: str
    samples: int
    signals_checked: int
    first_mismatch: IntegerMismatch | None

    @property
    def passed(self) -> bool:
        return self.samples != 0 and self.first_mismatch is None

    def to_dict(self) -> dict[str, Any]:
        issue = self.first_mismatch
        return {
            "model_digest": self.model_digest,
            "samples": self.samples,
            "signals_checked": self.signals_checked,
            "first_mismatch": None if issue is None else issue.to_dict(),
            "passed": self.passed,
        }


def audit_integer(model: IntModel, samples: Iterable[Any], *, codes: bool = False) -> IntegerAudit:
    runner = Runner(model)
    execute = runner.run_codes if codes else runner.run
    first = None
    seen = 0
    checked = 0
    for ordinal, inputs in enumerate(samples, 1):
        reference = integer_reference(model, inputs, codes=codes)
        result = execute(inputs, trace=True)
        assert result.trace is not None
        for name in model.signal_names:
            expected = reference[name]
            actual = result.trace[name]
            current = result.saturation[name]
            left = (expected.below, expected.above)
            right = (current.below, current.above)
            if first is None and (expected.codes != actual or left != right):
                first = IntegerMismatch(name, ordinal, expected.codes, actual, left, right)
            checked += 1
        seen += 1
    return IntegerAudit(model.digest, seen, checked, first)
