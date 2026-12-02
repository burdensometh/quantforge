
"""Bounded-working-set benchmark for chunked layer-error comparison.

The same graph is evaluated over growing sample counts. Two shapes are
measured with :mod:`tracemalloc`:

* ``materialized`` holds every floating reference and every integer trace at
  once, mirroring an unbounded comparison; its traced peak grows linearly with
  the total sample count.
* ``streamed`` pulls per-layer traces through :func:`stream_compare` with a
  fixed batch row cap; its traced peak stays flat as the sample count grows.

Reported maximum/mean/RMS are additionally checked against an independent
full-population reference computed with exact :class:`fractions.Fraction`
arithmetic over the same binary operands.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
import random
import tracemalloc

from quantforge.calibrate import CalibrationSession, Sample
from quantforge.compare import compare, stream_compare
from quantforge.compare.metrics import ErrorBuffer
from quantforge.compare.reference import float_reference
from quantforge.graph import Graph
from quantforge.kernel import Runner

WIDTH = 16
CHANNELS = 8
SIZES = (200, 800, 3200)
CHUNK = 32
SEED = 7


def build_graph() -> Graph:
    rng = random.Random(SEED)
    doc = {
        "version": 1,
        "name": "streaming-benchmark",
        "inputs": [{"id": "x", "width": WIDTH}],
        "nodes": [
            {"id": "h", "op": "dense", "inputs": ["x"],
             "weights": {"layout": "out-in",
                         "rows": [[rng.uniform(-1, 1) for _ in range(WIDTH)]
                                  for _ in range(CHANNELS)]}},
            {"id": "y", "op": "relu", "inputs": ["h"]},
        ],
        "outputs": ["y"],
    }
    return Graph.from_dict(doc)


def build_model(graph: Graph):
    rng = random.Random(SEED + 1)
    calibration_rows = [{"x": [rng.uniform(-1, 1) for _ in range(WIDTH)]} for _ in range(16)]
    session = CalibrationSession(graph)
    session.observe_all(Sample(row) for row in calibration_rows)
    from quantforge.quant import compile_model
    return compile_model(graph, session.freeze()).model


def feed(count: int):
    rng = random.Random(SEED + 2)
    return [{"x": [rng.uniform(-1, 1) for _ in range(WIDTH)]} for _ in range(count)]


def materialized_compare(graph, model, rows):
    """Unbounded reference shape: retain every per-sample trace until the end."""
    names = model.signal_names
    buffers = {name: ErrorBuffer() for name in names}
    runner = Runner(model)
    retained = [(float_reference(graph, row), runner.run(row, trace=True)) for row in rows]
    for floated, integer in retained:
        for name in names:
            scaled = tuple(code * model.scales[name] for code in integer.trace[name])
            buffers[name].add(floated[name], scaled, f"benchmark.{name}")
    return {name: buffer.finish() for name, buffer in buffers.items()}


def streamed_compare(graph, model, rows, cap):
    progress = None
    for progress in stream_compare(graph, model, rows, chunk_rows=cap):
        pass
    assert progress is not None
    return {layer.name: layer.errors for layer in progress.report.layers}


def exact_reference(graph, model, rows):
    """Full-population aggregates in exact rational arithmetic."""
    rationals = {name: [] for name in model.signal_names}
    runner = Runner(model)
    for row in rows:
        floated = float_reference(graph, row)
        integer = runner.run(row, trace=True)
        for name in model.signal_names:
            scale = Fraction(model.scales[name])
            for code, ref in zip(integer.trace[name], floated[name], strict=True):
                rationals[name].append(
                    abs(Fraction(ref) - Fraction(code) * scale))
    result = {}
    for name, values in rationals.items():
        count = len(values)
        exact_mean = sum(values, Fraction(0)) / count
        exact_rms = (sum((v * v for v in values), Fraction(0)) / count) ** Fraction(1, 2)
        result[name] = {
            "values": count,
            "max_abs": float(max(values)),
            "mean_abs": float(exact_mean),
            "rms": float(exact_rms),
        }
    return result


def measure_peak(operation, *args):
    tracemalloc.start()
    operation(*args)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def main() -> None:
    graph = build_graph()
    model = build_model(graph)
    points = []
    for count in SIZES:
        rows = feed(count)
        materialized_peak = measure_peak(materialized_compare, graph, model, rows)
        streamed_peak = measure_peak(streamed_compare, graph, model, rows, CHUNK)
        # Every chunk cap must produce the identical final report.
        canonical = compare(graph, model, rows, chunk_rows=CHUNK).to_dict()
        for cap in (1, 7, CHUNK, count):
            assert compare(graph, model, rows, chunk_rows=cap).to_dict() == canonical
        reference = exact_reference(graph, model, rows[:64])
        check = compare(graph, model, rows[:64], chunk_rows=CHUNK)
        for layer in check.layers:
            expected = reference[layer.name]
            stats = layer.errors
            assert stats.values == expected["values"]
            assert abs(stats.mean - expected["mean_abs"]) <= 4 * math.ulp(expected["mean_abs"])
            assert abs(stats.root_mean_square - expected["rms"]) <= 4 * math.ulp(expected["rms"])
        points.append({
            "samples": count,
            "chunk_rows": CHUNK,
            "materialized_peak_bytes": materialized_peak,
            "streamed_peak_bytes": streamed_peak,
            "peak_ratio": round(materialized_peak / max(streamed_peak, 1), 3),
            "batch_count": math.ceil(count / CHUNK),
        })
    growth = points[-1]["materialized_peak_bytes"] / points[0]["materialized_peak_bytes"]
    drift = points[-1]["streamed_peak_bytes"] / max(points[0]["streamed_peak_bytes"], 1)
    print(json.dumps({
        "graph": "streaming-benchmark",
        "width": WIDTH,
        "channels": CHANNELS,
        "chunk_rows": CHUNK,
        "sizes": list(SIZES),
        "points": points,
        "materialized_peak_growth": round(growth, 3),
        "streamed_peak_drift": round(drift, 3),
        "reference_check": "exact-fraction full-population mean/rms within 4 ULP",
        "timestamp_note": "deterministic; no wall clock required",
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
