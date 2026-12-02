
"""Verify stored evidence against a fresh source and integer evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from ..calibrate import Calibration, Sample
from ..graph.contracts import fail
from ..graph.model import Graph
from ..kernel import Runner
from ..portable import ExecutionRecord
from ..quant import IntModel
from .analyze import audit_integer, compare
from .report import LayerReport, Report


@dataclass(frozen=True, slots=True)
class Difference:
    path: str
    recorded: Any
    replayed: Any

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "recorded": self.recorded, "replayed": self.replayed}


class _Differences:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.kept: list[Difference] = []
        self.count = 0

    def compare(self, label: str, recorded: Any, replayed: Any) -> None:
        if recorded != replayed:
            self.count += 1
            if len(self.kept) < self.limit:
                self.kept.append(Difference(label, recorded, replayed))

    def mapping(self, label: str, recorded: dict[str, Any], replayed: dict[str, Any]) -> None:
        for field in dict.fromkeys((*recorded, *replayed)):
            self.compare(f"{label}.{field}", recorded.get(field), replayed.get(field))


@dataclass(frozen=True, slots=True)
class Replay:
    report_digest: str
    run_digest: str | None
    samples: int
    reference_checked: int
    differences: int
    first: tuple[Difference, ...]
    missing_evidence: tuple[str, ...] = ()

    @property
    def matched(self) -> bool:
        return self.differences == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_digest": self.report_digest,
            "run_digest": self.run_digest,
            "samples": self.samples,
            "reference_checked": self.reference_checked,
            "matched": self.matched,
            "difference_count": self.differences,
            "first_differences": [item.to_dict() for item in self.first],
            "missing_evidence": list(self.missing_evidence),
        }


def _metrics(expected: LayerReport, actual: LayerReport, differences: _Differences) -> None:
    path = f"report.{expected.name}"
    differences.compare(f"{path}.violated", expected.violated, actual.violated)
    differences.mapping(f"{path}.error", expected.errors.to_dict(), actual.errors.to_dict())
    differences.mapping(f"{path}.saturation", expected.saturation.to_dict(), actual.saturation.to_dict())


def _compare_runs(previous: ExecutionRecord, current: ExecutionRecord,
                  model: IntModel, differences: _Differences) -> tuple[str, ...]:
    differences.compare("execution.samples", len(previous.rows), len(current.rows))
    for index, (left, right) in enumerate(zip(previous.rows, current.rows), 1):
        for name in model.outputs:
            for channel, (prior, observed) in enumerate(zip(left.codes[name], right.codes[name], strict=True)):
                differences.compare(f"execution.rows[{index}].{name}[{channel}].code", prior, observed)
    for name in model.signal_names:
        differences.mapping(f"execution.saturation.{name}", previous.saturation[name].to_dict(),
                            current.saturation[name].to_dict())
    missing: list[str] = []
    if previous.rounding is None:
        # Historical execution records predate rounding evidence; keep reading
        # them and annotate the missing section instead of failing the replay.
        missing.append("execution.rounding")
    elif current.rounding is not None:
        for name in model.signal_names:
            differences.mapping(f"execution.rounding.{name}",
                                previous.rounding.signals[name].to_dict(),
                                current.rounding.signals[name].to_dict())
    return tuple(missing)


def replay(graph: Graph, model: IntModel, recorded: Report, samples: Iterable[Sample], *,
           calibration: Calibration | None = None, execution: ExecutionRecord | None = None,
           verify_integer: bool = False, max_differences: int = 20) -> Replay:
    if type(max_differences) is not int or not 0 <= max_differences <= 1024:
        fail("bounds", "replay.max-differences", "expected integer from 0 through 1024")
    recorded.check_model(model)
    if recorded.coverage is not None:
        if calibration is None:
            fail("coverage", "replay", "provide calibration to verify recorded coverage")
        recorded.check_coverage(graph, calibration, model)
    if execution is not None:
        execution.check_model(model)
    inputs = tuple(sample.inputs for sample in samples)
    limits = {layer.name: layer.limit for layer in recorded.layers if layer.limit is not None}
    coverage = calibration if recorded.coverage is not None else None
    fresh = compare(graph, model, inputs, limits=limits, calibration=coverage)
    differences = _Differences(max_differences)
    differences.compare("report.samples", recorded.samples, fresh.samples)
    differences.compare("report.passed", recorded.passed, fresh.passed)
    for expected, actual in zip(recorded.layers, fresh.layers, strict=True):
        _metrics(expected, actual, differences)
    missing_evidence: tuple[str, ...] = ()
    if execution is not None:
        result = ExecutionRecord.from_batch(
            Runner(model).run_batch(inputs, evidence=True))
        missing_evidence = _compare_runs(execution, result, model, differences)
    reference_checked = 0
    if verify_integer:
        audit = audit_integer(model, inputs)
        reference_checked = audit.signals_checked
        if audit.first_mismatch is not None:
            differences.compare("integer-reference", None, audit.first_mismatch.to_dict())
    return Replay(recorded.digest, None if execution is None else execution.digest,
                  fresh.samples, reference_checked, differences.count, tuple(differences.kept),
                  missing_evidence)
