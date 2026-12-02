
"""Command-line operation of the QuantForge compile and inference pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from . import __version__
from .calibrate.coverage import project
from .cli_diagnostics import COMMANDS, add_diagnostics, dispatch_diagnostics
from .compare import load_report
from .graph.contracts import QuantForgeError, fail
from .kernel.inspection import summarize
from .portable import load_calibration, load_execution, load_graph, load_model
from .portable.io import read_document
from .workflow import audit_file, calibrate_file, check_chain, compare_file
from .workflow import compile_file, execute_file, migrate_calibration_file, reuse_calibration


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quantforge", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    calibrate = commands.add_parser("calibrate", help="observe and freeze a sample stream")
    calibrate.add_argument("graph", type=Path)
    calibrate.add_argument("samples", type=Path)
    calibrate.add_argument("-o", "--output", type=Path, required=True)
    calibrate.add_argument("--checkpoint", action="store_true", help="persist each accepted row")
    calibrate.add_argument("--resume", action="store_true", help="append fresh rows to an open checkpoint")
    calibrate.add_argument("--keep-open", action="store_true", help="leave a checkpoint collecting")
    calibrate.add_argument("--reuse", type=Path, metavar="CACHE",
                           help="reuse per-signal ranges from an existing calibration cache")

    migrate = commands.add_parser(
        "migrate-calibration",
        help="upgrade a whole-graph v1 calibration cache to per-signal v2 provenance")
    migrate.add_argument("graph", type=Path)
    migrate.add_argument("source", type=Path)
    migrate.add_argument("-o", "--output", type=Path, required=True)

    compile_graph = commands.add_parser("compile", help="write a portable v1 int8 model")
    compile_graph.add_argument("graph", type=Path)
    compile_graph.add_argument("calibration", type=Path)
    compile_graph.add_argument("-o", "--output", type=Path, required=True)

    run = commands.add_parser("run", help="execute the loaded model over JSONL inputs")
    run.add_argument("model", type=Path)
    run.add_argument("samples", type=Path)
    run.add_argument("-o", "--output", type=Path)
    run.add_argument("--codes", action="store_true", help="consume pre-encoded int8 vectors")

    score = commands.add_parser("compare", help="measure layer error against the floating reference")
    score.add_argument("graph", type=Path)
    score.add_argument("model", type=Path)
    score.add_argument("samples", type=Path)
    score.add_argument("--calibration", type=Path)
    score.add_argument("--limits", type=Path, help="JSON object of absolute limits by signal")
    score.add_argument("-o", "--output", type=Path)

    verify = commands.add_parser("audit-integer", help="compare integer traces with the scalar reference")
    verify.add_argument("model", type=Path)
    verify.add_argument("samples", type=Path)
    verify.add_argument("--codes", action="store_true")

    check = commands.add_parser("check-chain", help="check provenance and round-trip artifact compatibility")
    check.add_argument("graph", type=Path)
    check.add_argument("model", type=Path)
    check.add_argument("--calibration", type=Path)
    check.add_argument("--execution", type=Path)
    check.add_argument("--report", type=Path)
    check.add_argument("--recompile", action="store_true")

    inspect = commands.add_parser("inspect", help="read and validate an existing v1 artifact")
    inspect.add_argument("kind", choices=("graph", "calibration", "model", "execution", "report"))
    inspect.add_argument("file", type=Path)
    inspect.add_argument("--graph", type=Path, help="source graph for calibration inspection")
    inspect.add_argument("--model", type=Path, help="compiled model for execution or report inspection")
    inspect.add_argument("--full", action="store_true", help="print complete model payload")
    add_diagnostics(commands)
    return parser


def _inspect(args: argparse.Namespace) -> dict[str, Any]:
    if args.kind == "graph":
        graph = load_graph(args.file)
        return {"digest": graph.digest, "graph": graph.to_dict(),
                "consumers": dict(graph.consumers())}
    if args.kind == "model":
        model = load_model(args.file)
        return {"digest": model.digest, "payload": model.to_dict()} if args.full else summarize(model)
    if args.kind == "calibration":
        graph = None if args.graph is None else load_graph(args.graph)
        stats = load_calibration(args.file, graph)
        coverage = None if graph is None else [row.to_dict() for row in project(graph, stats)]
        return {"digest": stats.digest, "statistics": stats.to_dict(), "coverage": coverage}
    model = None if args.model is None else load_model(args.model)
    if args.kind == "execution":
        record = load_execution(args.file, model)
    else:
        record = load_report(args.file, model)
    return {"digest": record.digest, "payload": record.to_dict()}


def _dispatch(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    if args.command == "calibrate":
        if args.reuse is not None:
            result = reuse_calibration(
                args.graph, args.samples, args.reuse, args.output,
                checkpoint=args.checkpoint, resume=args.resume, keep_open=args.keep_open)
            return {"digest": result.state.digest, "status": result.state.status,
                    "samples": result.state.samples, "reuse": result.plan.to_dict()}, 0
        state = calibrate_file(args.graph, args.samples, args.output, checkpoint=args.checkpoint,
                               resume=args.resume, keep_open=args.keep_open)
        return {"digest": state.digest, "status": state.status, "samples": state.samples}, 0
    if args.command == "migrate-calibration":
        migration = migrate_calibration_file(args.graph, args.source, args.output)
        return migration.to_dict(), 0
    if args.command == "compile":
        compiled = compile_file(args.graph, args.calibration, args.output)
        return {"digest": compiled.model.digest, "work": compiled.facts.to_dict()}, 0
    if args.command == "run":
        run = execute_file(args.model, args.samples, args.output, codes=args.codes)
        return {"digest": run.digest, "payload": run.to_dict()}, 0
    if args.command == "compare":
        limits = None if args.limits is None else read_document(args.limits)
        if limits is not None and not isinstance(limits, dict):
            fail("type", "limits", "expected an object")
        if args.output is not None and args.limits is not None:
            from .workflow import _different_paths
            _different_paths((args.limits,), args.output)
        report = compare_file(args.graph, args.model, args.samples, args.output, limits=limits,
                              calibration_path=args.calibration)
        return {"digest": report.digest, "payload": report.to_dict()}, 0 if report.passed else 3
    if args.command == "audit-integer":
        audit = audit_file(args.model, args.samples, codes=args.codes)
        return audit.to_dict(), 0 if audit.passed else 3
    if args.command == "check-chain":
        chain = check_chain(args.graph, args.model, calibration_path=args.calibration,
                            report_path=args.report, execution_path=args.execution,
                            recompile=args.recompile)
        return chain.to_dict(), 0
    if args.command in COMMANDS:
        return dispatch_diagnostics(args)
    return _inspect(args), 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result, status = _dispatch(args)
        print(json.dumps(result, sort_keys=True, ensure_ascii=True, allow_nan=False))
    except (QuantForgeError, OSError, ValueError) as exc:
        print(f"quantforge: {exc}", file=sys.stderr)
        return 2
    return status
