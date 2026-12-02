
"""Read-only diagnostic commands for examining v1 artifacts."""

from __future__ import annotations

from argparse import Namespace, _SubParsersAction
from pathlib import Path
from typing import Any

from .calibrate import read_samples
from .calibrate.diagnostics import review_ranges
from .calibrate.diff import diff_calibration
from .calibrate.scan import scan_file
from .compare import load_report
from .compare.compilation import audit_compilation
from .compare.measurement import measure_sample
from .compare.regression import assess_recalibration
from .compare.replay import replay
from .graph.contracts import fail
from .graph.inspect import inspect_graph
from .kernel.bounds import preflight
from .kernel.evidence import collect_rounding_evidence
from .kernel.witness import explain
from .portable import load_calibration, load_execution, load_graph, load_model
from .portable.io import read_document, write_document
from .quant.diff import diff_models

ROUNDING_COMMANDS = ("rounding-evidence", "evidence", "rounding",
                     "rounding-stats", "rounding-report")

COMMANDS = ("topology", "review-ranges", "diff-calibration", "diff-model",
            "explain", "measure", "replay", "scan-feed", "preflight", "audit-compile",
            "regression", *ROUNDING_COMMANDS)


def add_diagnostics(commands: _SubParsersAction) -> None:
    regression = commands.add_parser("regression", help="compare two models against the same evaluation rows")
    regression.add_argument("graph", type=Path)
    regression.add_argument("previous", type=Path)
    regression.add_argument("candidate", type=Path)
    regression.add_argument("samples", type=Path)
    regression.add_argument("--signal", action="append", help="select one or more signal IDs")


    scan = commands.add_parser("scan-feed", help="validate samples without writing statistics")
    scan.add_argument("graph", type=Path)
    scan.add_argument("samples", type=Path)
    scan.add_argument("--evaluate", action="store_true", help="also validate floating computation")
    scan.add_argument("--max-issues", type=int, default=20)

    bounds = commands.add_parser("preflight", help="propagate input code intervals through the model")
    bounds.add_argument("model", type=Path)
    bounds.add_argument("--constraints", type=Path, help="JSON object of code intervals by input")
    bounds.add_argument("--channels", action="store_true", help="include full channel bounds")

    compilation = commands.add_parser("audit-compile", help="verify model coefficients and scaling")
    compilation.add_argument("graph", type=Path)
    compilation.add_argument("calibration", type=Path)
    compilation.add_argument("model", type=Path)
    compilation.add_argument("--max-examples", type=int, default=20)


    topology = commands.add_parser("topology", help="show graph nodes and reachable outputs")
    topology.add_argument("graph", type=Path)
    topology.add_argument("--output", action="append", help="select one or more declared outputs")

    ranges = commands.add_parser("review-ranges", help="compare new samples to calibration bounds")
    ranges.add_argument("graph", type=Path)
    ranges.add_argument("calibration", type=Path)
    ranges.add_argument("samples", type=Path)
    ranges.add_argument("--signal", action="append", help="select one or more signal IDs")

    calibration = commands.add_parser("diff-calibration", help="compare the ranges of two snapshots")
    calibration.add_argument("graph", type=Path)
    calibration.add_argument("previous", type=Path)
    calibration.add_argument("current", type=Path)

    diff = commands.add_parser("diff-model", help="explain changes between two model payloads")
    diff.add_argument("previous", type=Path)
    diff.add_argument("current", type=Path)

    witness = commands.add_parser("explain", help="show selected integer values and their operands")
    witness.add_argument("model", type=Path)
    witness.add_argument("samples", type=Path)
    witness.add_argument("--row", type=int, default=1, help="sample ordinal, starting at 1")
    witness.add_argument("--at", action="append", metavar="SIGNAL:INDEX",
                         help="select a zero-based channel, may be repeated")
    witness.add_argument("--codes", action="store_true")

    measure = commands.add_parser("measure", help="show float and integer reference values for a row")
    measure.add_argument("graph", type=Path)
    measure.add_argument("model", type=Path)
    measure.add_argument("samples", type=Path)
    measure.add_argument("signal")
    measure.add_argument("--row", type=int, default=1, help="sample ordinal, starting at 1")

    verify = commands.add_parser("replay", help="recompute and check stored measurement evidence")
    verify.add_argument("graph", type=Path)
    verify.add_argument("model", type=Path)
    verify.add_argument("report", type=Path)
    verify.add_argument("samples", type=Path)
    verify.add_argument("--calibration", type=Path)
    verify.add_argument("--execution", type=Path)
    verify.add_argument("--audit", action="store_true", help="verify all integer traces")
    verify.add_argument("--max-differences", type=int, default=20)

    rounding = commands.add_parser(
        "rounding-evidence",
        aliases=("evidence", "rounding", "rounding-stats", "rounding-report"),
        help="record the true rounding classes, ratios and saturation events per signal")
    rounding.add_argument("model", type=Path)
    rounding.add_argument("samples", type=Path)
    rounding.add_argument("-o", "--output", type=Path,
                          help="write the evidence report as a JSON document")
    rounding.add_argument("--codes", action="store_true",
                          help="consume pre-encoded int8 vectors; input signals skip rounding")


def _sample(path: Path, ordinal: int) -> Any:
    if ordinal < 1:
        fail("row", str(path), "sample ordinal starts at 1")
    for pos, sample in enumerate(read_samples(path), 1):
        if pos == ordinal:
            return sample.inputs
    fail("row", str(path), f"sample {ordinal} is absent")


def _coordinates(entries: list[str] | None) -> dict[str, tuple[int, ...]] | None:
    if entries is None:
        return None
    targets: dict[str, list[int]] = {}
    for item in entries:
        signal, _, position = item.partition(":")
        if not signal or not position.isascii() or not position.isdecimal() or len(position) > 6:
            fail("coordinate", "explain", "expected SIGNAL:INDEX")
        targets.setdefault(signal, []).append(int(position))
    return {name: tuple(positions) for name, positions in targets.items()}


def dispatch_diagnostics(args: Namespace) -> tuple[dict[str, Any], int]:
    if args.command in ROUNDING_COMMANDS:
        model = load_model(args.model)
        samples = tuple(read_samples(args.samples))
        evidence = collect_rounding_evidence(
            model, (sample.inputs for sample in samples), codes=args.codes)
        result = {
            "model_digest": model.digest,
            "samples": len(samples),
            "source_codes": args.codes,
            "rounding": evidence.to_dict(),
        }
        output = getattr(args, "output", None)
        if output is not None:
            write_document(output, result)
        return result, 0
    if args.command == "regression":
        graph = load_graph(args.graph)
        previous = load_model(args.previous)
        candidate = load_model(args.candidate)
        signals = None if args.signal is None else tuple(args.signal)
        result = assess_recalibration(graph, previous, candidate, read_samples(args.samples),
                                      signals=signals)
        return result.to_dict(), 0
    if args.command == "scan-feed":
        result = scan_file(load_graph(args.graph), args.samples,
                           evaluate_graph=args.evaluate, max_issues=args.max_issues)
        return result.to_dict(), 0 if result.valid else 3
    if args.command == "preflight":
        model = load_model(args.model)
        constraints = None if args.constraints is None else read_document(args.constraints)
        result = preflight(model, constraints)
        return result.to_dict(include_channels=args.channels), 0
    if args.command == "audit-compile":
        graph = load_graph(args.graph)
        stats = load_calibration(args.calibration, graph)
        model = load_model(args.model)
        result = audit_compilation(graph, stats, model, max_examples=args.max_examples)
        return result.to_dict(), 0 if result.matched else 3
    if args.command == "topology":
        graph = load_graph(args.graph)
        selection = None if args.output is None else tuple(args.output)
        return inspect_graph(graph, selection).to_dict(), 0
    if args.command == "review-ranges":
        graph = load_graph(args.graph)
        calibration = load_calibration(args.calibration, graph)
        signals = None if args.signal is None else tuple(args.signal)
        review = review_ranges(graph, calibration, read_samples(args.samples), signals=signals)
        return review.to_dict(), 0
    if args.command == "diff-calibration":
        graph = load_graph(args.graph)
        previous = load_calibration(args.previous, graph)
        current = load_calibration(args.current, graph)
        return diff_calibration(graph, previous, current).to_dict(), 0
    if args.command == "diff-model":
        previous = load_model(args.previous)
        current = load_model(args.current)
        return diff_models(previous, current).to_dict(), 0
    if args.command == "explain":
        model = load_model(args.model)
        result = explain(model, _sample(args.samples, args.row), _coordinates(args.at),
                         codes=args.codes)
        return result.to_dict(), 0
    if args.command == "measure":
        graph = load_graph(args.graph)
        model = load_model(args.model)
        result = measure_sample(graph, model, _sample(args.samples, args.row), args.signal)
        return result.to_dict(), 0
    graph = load_graph(args.graph)
    model = load_model(args.model)
    report = load_report(args.report, model)
    calibration = None if args.calibration is None else load_calibration(args.calibration, graph)
    execution = None if args.execution is None else load_execution(args.execution, model)
    result = replay(graph, model, report, read_samples(args.samples), calibration=calibration,
                    execution=execution, verify_integer=args.audit,
                    max_differences=args.max_differences)
    return result.to_dict(), 0 if result.matched else 3
