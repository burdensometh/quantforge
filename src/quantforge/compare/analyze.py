
"""Compare source and integer traces and verify the integer reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping

from ..calibrate import Calibration
from ..calibrate.coverage import project
from ..graph.contracts import fail, finite
from ..graph.model import Graph
from ..kernel import Runner, Saturation
from ..quant import IntModel
from .metrics import StreamingErrorAccumulator, chunk_rows as validate_chunk_rows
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


class _ComparisonState:
    """Per-comparison scalar state. No per-sample arrays are retained."""

    def __init__(self, graph: Graph, model: IntModel, budgets: Mapping[str, float],
                 coverage: tuple | None) -> None:
        self.graph = graph
        self.model = model
        self.budgets = budgets
        self.coverage = coverage
        self.names = model.signal_names
        self.errors = {name: StreamingErrorAccumulator() for name in self.names}
        self.saturation = {name: Saturation() for name in self.names}
        self.samples_seen = 0

    def observe(self, floated: Mapping[str, tuple[float, ...]], integer: Any) -> None:
        assert integer.trace is not None
        for name in self.names:
            scaled = tuple(value * self.model.scales[name] for value in integer.trace[name])
            self.errors[name].add(floated[name], scaled, f"comparison.{name}")
            self.saturation[name] = self.saturation[name].merge(integer.saturation[name])
        self.samples_seen += 1

    def report(self) -> Report:
        layers = []
        for name in self.names:
            metrics = self.errors[name].finish()
            limit = self.budgets.get(name)
            violation = (limit is not None and metrics.maximum is not None
                         and metrics.maximum > limit)
            layers.append(LayerReport(name, self.graph.widths[name], name in self.graph.outputs,
                                      metrics, self.saturation[name], limit, violation))
        return Report(self.graph.digest, self.model.digest, self.samples_seen,
                      tuple(layers), self.coverage)


@dataclass(frozen=True, slots=True)
class ComparisonProgress:
    """A readable report over every sample observed so far."""

    samples: int
    batch_rows: int
    report: Report

    @property
    def passed(self) -> bool:
        return self.report.passed


def stream_compare(graph: Graph, model: IntModel, samples: Iterable[Any], *,
                   limits: Mapping[str, float] | None = None,
                   calibration: Calibration | None = None,
                   chunk_rows: int | None = None) -> Iterator[ComparisonProgress]:
    """Stream layer traces in bounded row batches and yield a report per batch.

    The runner delivers at most ``chunk_rows`` traced rows at a time and each
    batch is released before the next is fetched, so the comparison's extra
    working set never grows with the total sample count. Statistics are merged
    through fixed-size scalar accumulators, hence the batch cap changes neither
    the reported numbers nor any pass/fail verdict. An empty stream yields one
    progress object carrying empty observations. If the input tail fails, the
    progress objects already yielded stay valid and readable.
    """
    check_pair(graph, model)
    cap = validate_chunk_rows(chunk_rows)
    budgets = _validate_limits(limits or {}, graph)
    coverage = None
    if calibration is not None:
        if calibration.digest != model.calibration_digest:
            fail("calibration-identity", "comparison", "selected statistics did not compile the model")
        coverage = project(graph, calibration)
    state = _ComparisonState(graph, model, budgets, coverage)
    runner = Runner(model)
    yielded = False
    if cap == 0:
        for sample in samples:
            state.observe(float_reference(graph, sample), runner.run(sample, trace=True))
        if state.samples_seen:
            yielded = True
            yield ComparisonProgress(state.samples_seen, state.samples_seen, state.report())
    else:
        floated_rows: list[Mapping[str, tuple[float, ...]]] = []

        def paired() -> Iterator[Any]:
            for sample in samples:
                floated_rows.append(float_reference(graph, sample))
                yield sample

        for batch in runner.iter_batches(paired(), max_rows=cap, trace=True):
            if len(floated_rows) != len(batch.rows):
                fail("coverage", "comparison", "batch lost trace rows")
            for floated, integer in zip(floated_rows, batch.rows, strict=True):
                state.observe(floated, integer)
            rows = len(batch.rows)
            floated_rows.clear()
            yielded = True
            yield ComparisonProgress(state.samples_seen, rows, state.report())
    if not yielded:
        yield ComparisonProgress(0, 0, state.report())


def compare(graph: Graph, model: IntModel, samples: Iterable[Any], *,
            limits: Mapping[str, float] | None = None, calibration: Calibration | None = None,
            chunk_rows: int | None = None) -> Report:
    """Compare source and integer traces, optionally in bounded row batches."""
    progress: ComparisonProgress | None = None
    for progress in stream_compare(graph, model, samples, limits=limits,
                                   calibration=calibration, chunk_rows=chunk_rows):
        pass
    assert progress is not None
    return progress.report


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
