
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
from .metrics import ErrorBuffer, check_floor
from .reference import float_reference, integer_reference
from .report import LayerReport, RelativeReport, Report


def check_pair(graph: Graph, model: IntModel) -> None:
    if graph.digest != model.graph_digest:
        fail("graph-identity", "comparison", "integer model belongs to a different graph")
    if graph.inputs != model.inputs or graph.outputs != model.outputs or graph.widths != model.widths:
        fail("shape", "comparison", "graph and integer model declare different endpoints")
    expected = tuple((node.name, node.op, node.inputs) for node in graph.nodes)
    actual = tuple((node.name, node.op, node.inputs) for node in model.nodes)
    if expected != actual:
        fail("topology", "comparison", "integer model diverges from source topology")


def _validate_limits(limits: Mapping[str, float], graph: Graph,
                     label: str = "limits") -> dict[str, float]:
    result = {}
    for name, value in limits.items():
        if name not in graph.widths:
            fail("reference", label, f"unknown signal {name}")
        limit = finite(value, f"{label}.{name}")
        if limit < 0:
            fail("limit", f"{label}.{name}", "limit must be nonnegative")
        result[name] = limit
    return result


def compare(graph: Graph, model: IntModel, samples: Iterable[Any], *,
            limits: Mapping[str, float] | None = None, calibration: Calibration | None = None,
            relative_floor: float | None = None,
            relative_limits: Mapping[str, float] | None = None) -> Report:
    check_pair(graph, model)
    budgets = _validate_limits(limits or {}, graph)
    relative_budgets: dict[str, float] | None = None
    floor: float | None = None
    if relative_limits is not None:
        relative_budgets = _validate_limits(relative_limits, graph, "relative_limits")
    if relative_floor is not None:
        floor = check_floor(relative_floor, "relative_floor")
    if floor is None and relative_budgets is not None:
        fail("relative", "relative_floor", "relative limits require a positive floor")
    coverage = None
    if calibration is not None:
        if calibration.digest != model.calibration_digest:
            fail("calibration-identity", "comparison", "selected statistics did not compile the model")
        coverage = project(graph, calibration)
    runner = Runner(model)
    names = model.signal_names
    errors = {name: ErrorBuffer(floor) for name in names}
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
        relative = None
        if floor is not None:
            relative_errors = errors[name].finish_relative()
            relative_limit = None if relative_budgets is None else relative_budgets.get(name)
            relative_violation = (relative_limit is not None and relative_errors.maximum is not None
                                  and relative_errors.maximum > relative_limit)
            relative = RelativeReport(relative_errors, relative_limit, relative_violation)
        layers.append(LayerReport(name, graph.widths[name], name in graph.outputs,
                                  metrics, saturation[name], limit, violation, relative))
    return Report(graph.digest, model.digest, samples_seen, tuple(layers), coverage, floor)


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
