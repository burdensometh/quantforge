
# QuantForge

QuantForge observes a fixed floating-point graph, compiles a symmetric int8
model, runs the compiled graph, and reports layer errors against a scalar
floating reference. It runs on Python 3.12 and has no runtime dependencies.

## Install and use

```sh
python3 -m pip install --no-build-isolation .
mkdir -p out
quantforge calibrate fixtures/branch.json fixtures/calibration.jsonl -o out/calibration.qf
quantforge compile fixtures/branch.json out/calibration.qf -o out/model.qf
quantforge run out/model.qf fixtures/evaluation.jsonl -o out/execution.qf
quantforge compare fixtures/branch.json out/model.qf fixtures/evaluation.jsonl \
  --calibration out/calibration.qf -o out/report.qf
quantforge audit-integer out/model.qf fixtures/evaluation.jsonl
quantforge check-chain fixtures/branch.json out/model.qf \
  --calibration out/calibration.qf --execution out/execution.qf --report out/report.qf --recompile
```

The module entry point is `python3 -m quantforge`. CLI output is JSON on
stdout. Exit 2 denotes invalid inputs or an I/O error. The comparison and
integer audit return 3 when the result does not pass their criteria. A
comparison that exceeds a limit still writes its result when given an
output path. Inspect an existing artifact with `quantforge inspect`.

`quantforge run --evidence` (also `--rounding-evidence`) embeds optional
per-signal rounding evidence in the execution artifact: exact-division,
positive-tie, negative-tie and other-fractional counts classified from the
exact pre-rounding ratio, per-class ratios over the signal's actual
rounding events (`null` when the denominator is zero; `--codes` inputs are
pre-encoded and contribute no input rounding), plus the existing separate
strict endpoint saturation counters. The `rounding-evidence` diagnostic
prints the same evidence for a fresh run. Execution files from older
versions still load and are annotated with the missing `rounding` section.

The input graph is a v1 JSON document. It declares named vectors, nodes,
and ordered outputs. Dense weights declare `out-in` or `in-out` layout.
Dense, ReLU, Add, Concat and Identity are supported over fixed-width
vectors. A JSONL sample is a vector for a single input, an object keyed
by input port, or an object with a sample `id` and `inputs`. Blank lines
are ignored. Values must be finite. Each sample is evaluated before
its observations become visible to calibration.

Use `--checkpoint --keep-open` to save a collecting snapshot after
each accepted row. Use `--checkpoint --resume` with the next set of rows
to append and freeze. Conflicting writers are rejected with the persisted generation. The caller
selects the unprocessed suffix. Sample IDs contribute to the accepted
prefix evidence. An empty calibration can be inspected and saved.
Compilation requires a frozen calibration containing a sample.

See [the v1 format](docs/v1.md) for storage and arithmetic. Run the
fixture demo with `python3 examples/demo.py out/demo`. Run the core
workload benchmark with `python3 benchmarks/workload.py`.
Use `python3 -m unittest discover -s tests -v` for the full suite.

## Read-only diagnostics

- `topology` shows the producers and graph depth for selected outputs.
- `scan-feed` validates sample rows and can evaluate the graph on each row.
- `review-ranges` finds samples outside a frozen calibration range.
- `diff-calibration` and `diff-model` describe changes between saved artifacts.
- `preflight` propagates conservative code intervals from inputs through each
  operator. Interval analysis may include values that cannot be attained together.
- `explain` shows runtime integer operands and Dense accumulators for one row.
- `rounding-evidence` records per-signal exact-rounding classes and ratios for a feed (`--codes` excludes pre-encoded inputs).
- `measure` pairs a selected row and layer with both independent references.
- `audit-compile` checks the compiled scales, coefficients, bias and axis using
  source weights and frozen activation statistics.
- `replay` recomputes a saved report with a caller-supplied evaluation feed.
  Include its v1 execution result to check the saved codes and saturation counts.
