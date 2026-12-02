
"""Small reproducible fixed dual 127x67 Dense load and execution workload.

The reported execution peak is measured with ``tracemalloc`` after the model
has been loaded and the integer plan has been built, so model loading and
compilation are excluded from the number.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
import tempfile
import time
import tracemalloc

from quantforge.calibrate import CalibrationSession, Sample
from quantforge.graph import Graph
from quantforge.kernel import Runner
from quantforge.portable import load_model, save_model
from quantforge.quant import compile_model

SAMPLES = 24
FULL_TABLE_WORKSPACE_BYTES = 4 * 1024 * 1024


def fixture() -> tuple[Graph, list[list[float]]]:
    rng = random.Random(731)
    nodes = []
    for name in ("left", "right"):
        rows = [[rng.uniform(-1, 1) for _ in range(127)] for _ in range(67)]
        nodes.append({"id": name, "op": "dense", "inputs": ["x"],
                      "weights": {"layout": "out-in", "rows": rows}})
    nodes.extend([
        {"id": "relu", "op": "relu", "inputs": ["left"]},
        {"id": "result", "op": "add", "inputs": ["relu", "right"]},
    ])
    doc = {"version": 1, "name": "workload", "inputs": [{"id": "x", "width": 127}],
           "nodes": nodes, "outputs": ["result"]}
    return Graph.from_dict(doc), [[rng.uniform(-1, 1) for _ in range(127)] for _ in range(SAMPLES)]


def measure(operation, rounds: int) -> float:
    operation()
    timings = []
    for _ in range(rounds):
        started = time.perf_counter()
        operation()
        timings.append(time.perf_counter() - started)
    return round(statistics.median(timings) * 1000, 3)


def execution_peak(runner: Runner, vectors: list[list[float]]) -> tuple[int, int]:
    """Trace only the per-sample inference loop, not loading or compiling."""
    tracemalloc.start()
    checksum = sum(sum(runner.run(vector).codes["result"]) for vector in vectors)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return checksum, peak


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-bytes", type=int, default=None,
                        help="temporary Dense workspace budget per sample")
    args = parser.parse_args(argv)
    graph, vectors = fixture()
    session = CalibrationSession(graph)
    session.observe_all(Sample(vector) for vector in vectors)
    compiled = compile_model(graph, session.freeze())
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.qf"
        save_model(path, compiled.model)
        loaded = load_model(path)
        runner = Runner(loaded, workspace_bytes=args.workspace_bytes)

        def infer() -> int:
            return sum(sum(runner.run(vector).codes["result"]) for vector in vectors)

        model_read = measure(lambda: load_model(path), 7)
        inference = measure(infer, 7)
        checksum, peak = execution_peak(runner, vectors)
        whole_runner = Runner(loaded, workspace_bytes=FULL_TABLE_WORKSPACE_BYTES)
        whole_checksum, whole_peak = execution_peak(whole_runner, vectors)
        if checksum != whole_checksum:
            raise SystemExit("tiled and whole-table Dense execution disagree")
        if peak >= whole_peak:
            raise SystemExit("tiled Dense execution did not reduce the traced peak")
        print(json.dumps({
            "model_digest": runner.model.digest,
            "coefficients": compiled.facts.coefficients,
            "samples": len(vectors),
            "model_bytes": path.stat().st_size,
            "median_load_ms": model_read,
            "median_batch_ms": inference,
            "workspace_bytes": args.workspace_bytes,
            "dense_plan": [{"id": step.node.name, **step.tile.to_dict()}
                           for step in runner.plan.steps if step.tile is not None],
            "python_peak_traced_bytes": peak,
            "whole_table_python_peak_bytes": whole_peak,
            "peak_reduction_bytes": whole_peak - peak,
            "output_checksum": checksum,
        }, sort_keys=True))


if __name__ == "__main__":
    main()
