
"""Small reproducible model-load and multi-branch execution workload."""

from __future__ import annotations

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
    return Graph.from_dict(doc), [[rng.uniform(-1, 1) for _ in range(127)] for _ in range(24)]


def measure(operation, rounds: int) -> float:
    operation()
    timings = []
    for _ in range(rounds):
        started = time.perf_counter()
        operation()
        timings.append(time.perf_counter() - started)
    return round(statistics.median(timings) * 1000, 3)


def main() -> None:
    graph, vectors = fixture()
    session = CalibrationSession(graph)
    session.observe_all(Sample(vector) for vector in vectors)
    compiled = compile_model(graph, session.freeze())
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.qf"
        save_model(path, compiled.model)
        runner = Runner(load_model(path))

        def infer() -> int:
            return sum(sum(runner.run(vector).codes["result"]) for vector in vectors)

        model_read = measure(lambda: load_model(path), 7)
        inference = measure(infer, 7)
        tracemalloc.start()
        checksum = infer()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(json.dumps({
            "model_digest": runner.model.digest,
            "coefficients": compiled.facts.coefficients,
            "samples": len(vectors),
            "model_bytes": path.stat().st_size,
            "median_load_ms": model_read,
            "median_batch_ms": inference,
            "python_peak_traced_bytes": peak,
            "output_checksum": checksum,
        }, sort_keys=True))


if __name__ == "__main__":
    main()
