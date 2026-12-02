
"""Compare source and integer traces and verify the integer reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from ..calibrate import Calibration
from ..calibrate.coverage import project
from ..graph.contracts import fail, finite
from ..graph.model import Graph
from ..kernel import Runner, Saturation
from ..kernel.bounds import preflight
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
                                  metrics, saturation[name], limit, violation))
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
class BoundViolation:
    """A reference code from a legal sample that escapes its preflight bound."""

    layer: str
    sample: int
    channel: int
    code: int
    low: int
    high: int
    basis: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "sample": self.sample,
            "channel": self.channel,
            "code": self.code,
            "bound": [self.low, self.high],
            "basis": self.basis,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class IntegerAudit:
    model_digest: str
    samples: int
    signals_checked: int
    first_mismatch: IntegerMismatch | None
    preflight: dict[str, Any] | None = None
    bound_violations: tuple[BoundViolation, ...] = ()

    @property
    def passed(self) -> bool:
        return (
            self.samples != 0
            and self.first_mismatch is None
            and not self.bound_violations
        )

    def to_dict(self) -> dict[str, Any]:
        issue = self.first_mismatch
        return {
            "model_digest": self.model_digest,
            "samples": self.samples,
            "signals_checked": self.signals_checked,
            "first_mismatch": None if issue is None else issue.to_dict(),
            "preflight": self.preflight,
            "bound_violations": [entry.to_dict() for entry in self.bound_violations],
            "passed": self.passed,
        }


def audit_integer(model: IntModel, samples: Iterable[Any], *, codes: bool = False,
                  constraints: Mapping[str, Any] | None = None,
                  max_bound_violations: int = 20) -> IntegerAudit:
    """Compare production integer traces with the scalar reference.

    The audit also runs the interval preflight (with the caller's input
    constraints, or the full int8 range) and checks every reference code from
    the legal samples against the propagated bounds. Both the conservative and
    the exact-cancellation basis are carried as readable evidence, and any code
    that falls outside its bound is reported as a located bound violation.
    """

    runner = Runner(model)
    execute = runner.run_codes if codes else runner.run
    bound_map = preflight(model, constraints).channel_map()
    preflight_evidence = {
        name: [entry.to_dict() for entry in channels]
        for name, channels in bound_map.items()
    }
    first = None
    violations: list[BoundViolation] = []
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
            for channel, code in enumerate(expected.codes):
                bound = bound_map[name][channel]
                if not bound.clipped.low <= code <= bound.clipped.high:
                    if len(violations) < max_bound_violations:
                        violations.append(BoundViolation(
                            name, ordinal, channel, code,
                            bound.clipped.low, bound.clipped.high,
                            bound.basis, bound.detail,
                        ))
            checked += 1
        seen += 1
    return IntegerAudit(model.digest, seen, checked, first,
                        preflight_evidence, tuple(violations))
