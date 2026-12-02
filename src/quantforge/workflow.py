
"""High-level workflows exposed by the native command and Python API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .calibrate import Calibration, CalibrationSession, read_samples
from .compare import Report, compare, load_report, save_report
from .compare.analyze import IntegerAudit, audit_integer, check_pair, select_fallback
from .graph.contracts import fail
from .graph.model import Graph
from .kernel import Runner
from .portable import ExecutionRecord, load_calibration, load_execution, load_graph
from .portable import load_model, open_checkpoint, save_calibration, save_execution, save_model
from .quant import Compilation, IntModel, compile_model


def _different_paths(inputs: tuple[str | Path, ...], output: str | Path) -> None:
    destination = Path(output).resolve()
    for path in inputs:
        source = Path(path)
        if source.resolve() == destination:
            fail("path-conflict", str(output), f"output would replace input {path}")
        if destination.exists() and source.exists() and destination.samefile(source):
            fail("path-conflict", str(output), f"output aliases input {path}")


def calibrate_file(graph_path: str | Path, samples_path: str | Path, output: str | Path, *,
                   checkpoint: bool = False, resume: bool = False,
                   keep_open: bool = False) -> Calibration:
    _different_paths((graph_path, samples_path), output)
    if resume and not checkpoint:
        fail("argument", "calibrate", "resume requires a checkpoint")
    if keep_open and not checkpoint:
        fail("argument", "calibrate", "keep-open requires a checkpoint")
    graph = load_graph(graph_path)
    if checkpoint:
        session = open_checkpoint(output, graph, resume=resume)
    else:
        session = CalibrationSession(graph)
    session.observe_all(read_samples(samples_path))
    state = session.state if keep_open else session.freeze()
    if not checkpoint:
        save_calibration(output, state)
    return state


def compile_file(graph_path: str | Path, calibration_path: str | Path,
                 output: str | Path, *, fallback: tuple[str, ...] | None = None,
                 fallback_report: str | Path | None = None) -> Compilation:
    inputs = (graph_path, calibration_path)
    if fallback_report is not None:
        inputs += (fallback_report,)
    _different_paths(inputs, output)
    graph = load_graph(graph_path)
    calibration = load_calibration(calibration_path)
    chosen = fallback
    if chosen is None and fallback_report is not None:
        chosen = _select_from_report(graph, calibration, fallback_report)
    elif chosen is not None and fallback_report is not None:
        fail("argument", "compile", "--fallback and --fallback-from are exclusive")
    compilation = compile_model(graph, calibration, fallback=chosen)
    save_model(output, compilation.model)
    return compilation


def _select_from_report(graph: Graph, calibration: Calibration,
                        report_path: str | Path) -> tuple[str, ...]:
    """Pick fallback layers from evaluation results measured on the plain candidate."""
    candidate = compile_model(graph, calibration).model
    report = load_report(report_path, candidate)
    if report.graph_digest != graph.digest:
        fail("graph-identity", "compile.fallback", "evaluation results belong to another graph")
    return select_fallback(graph, candidate, report)


def execute_file(model_path: str | Path, samples_path: str | Path, output: str | Path | None,
                 *, codes: bool = False) -> ExecutionRecord:
    if output is not None:
        _different_paths((model_path, samples_path), output)
    model = load_model(model_path)
    runner = Runner(model)
    batch = runner.run_batch((sample.inputs for sample in read_samples(samples_path)), codes=codes)
    record = ExecutionRecord.from_batch(batch)
    if output is not None:
        save_execution(output, record)
    return record


def compare_file(graph_path: str | Path, model_path: str | Path, sample_path: str | Path,
                 output: str | Path | None, *, limits: dict[str, float] | None = None,
                 calibration_path: str | Path | None = None) -> Report:
    inputs = (graph_path, model_path, sample_path)
    if calibration_path is not None:
        inputs += (calibration_path,)
    if output is not None:
        _different_paths(inputs, output)
    graph = load_graph(graph_path)
    model = load_model(model_path)
    calibration = None if calibration_path is None else load_calibration(calibration_path, graph)
    report = compare(graph, model, (sample.inputs for sample in read_samples(sample_path)),
                     limits=limits, calibration=calibration)
    if output is not None:
        save_report(output, report)
    return report


def audit_file(model_path: str | Path, sample_path: str | Path, *,
               codes: bool = False) -> IntegerAudit:
    model = load_model(model_path)
    return audit_integer(model, (sample.inputs for sample in read_samples(sample_path)),
                         codes=codes)


@dataclass(frozen=True, slots=True)
class Chain:
    graph: Graph
    model: IntModel
    calibration: Calibration | None
    report: Report | None
    execution: ExecutionRecord | None
    recompiled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_digest": self.graph.digest,
            "calibration_digest": None if self.calibration is None else self.calibration.digest,
            "model_digest": self.model.digest,
            "report_digest": None if self.report is None else self.report.digest,
            "report_passed": None if self.report is None else self.report.passed,
            "execution_digest": None if self.execution is None else self.execution.digest,
            "recompiled": self.recompiled,
        }


def check_chain(graph_path: str | Path, model_path: str | Path, *,
                calibration_path: str | Path | None = None,
                report_path: str | Path | None = None, execution_path: str | Path | None = None,
                recompile: bool = False) -> Chain:
    graph = load_graph(graph_path)
    model = load_model(model_path)
    check_pair(graph, model)
    calibration = None
    report = None
    execution = None
    if calibration_path is not None:
        calibration = load_calibration(calibration_path, graph)
        calibration.require_frozen(graph)
        if model.calibration_digest != calibration.digest:
            fail("calibration-identity", "chain", "selected statistics did not compile the model")
    if recompile:
        if calibration is None:
            fail("argument", "chain", "recompile requires frozen calibration")
        stored_fallback = tuple(node.name for node in model.nodes
                                if node.dense is not None and node.dense.fallback is not None)
        rebuilt = compile_model(graph, calibration, fallback=stored_fallback).model
        if rebuilt.digest != model.digest:
            fail("rebuild", "chain", "recompiled model differs from stored model")
    if report_path is not None:
        report = load_report(report_path, model)
        if calibration is not None and report.coverage is not None:
            report.check_coverage(graph, calibration, model)
    if execution_path is not None:
        execution = load_execution(execution_path, model)
    return Chain(graph, model, calibration, report, execution, recompile)
