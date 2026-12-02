
"""Explicit output selection: partial integer execution and reduced v1 records."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from quantforge.calibrate import CalibrationSession, read_samples
from quantforge.graph import QuantForgeError
from quantforge.graph.contracts import content_digest
from quantforge.kernel import Runner
from quantforge.portable import ExecutionRecord, load_execution, load_graph, load_model
from quantforge.portable import save_execution
from quantforge.portable.io import write_document
from quantforge.quant import compile_model, select_outputs
from quantforge.workflow import calibrate_file, compile_file, execute_file


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
GRAPH = FIXTURES / "branch.json"
TRAIN = FIXTURES / "calibration.jsonl"
EVAL = FIXTURES / "evaluation.jsonl"


def _compiled_model():
    graph = load_graph(GRAPH)
    session = CalibrationSession(graph)
    session.observe_all(read_samples(TRAIN))
    return graph, compile_model(graph, session.freeze()).model


class SelectionModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph, cls.model = _compiled_model()

    def test_ancestor_closure_and_order(self):
        selection = select_outputs(self.model, ("final", "merge"))
        self.assertEqual(selection.requested, ("final", "merge"))
        # final reaches every signal; merge excludes joined/final from its own branch
        only_merge = select_outputs(self.model, ("merge",))
        self.assertEqual(set(only_merge.active),
                         {"features", "residual", "left", "right", "positive", "merge"})
        self.assertNotIn("joined", only_merge.active)
        self.assertNotIn("final", only_merge.active)

    def test_unknown_duplicate_and_empty_selection_rejected(self):
        with self.assertRaisesRegex(QuantForgeError, "not a declared output"):
            select_outputs(self.model, ("nope",))
        with self.assertRaisesRegex(QuantForgeError, "duplicate"):
            select_outputs(self.model, ("merge", "merge"))
        with self.assertRaisesRegex(QuantForgeError, "at least one output"):
            select_outputs(self.model, ())
        # An intermediate signal that is not a declared output cannot be requested
        with self.assertRaisesRegex(QuantForgeError, "not a declared output"):
            select_outputs(self.model, ("left",))


class ReducedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph, cls.model = _compiled_model()
        cls.samples = tuple(sample.inputs for sample in read_samples(EVAL))
        cls.full = Runner(cls.model).run_batch(cls.samples)

    def test_reduced_codes_match_full_run_in_request_order(self):
        runner = Runner(self.model, ("final", "merge"))
        batch = runner.run_batch(self.samples)
        self.assertEqual(batch.selected_outputs, ("final", "merge"))
        self.assertTrue(batch.reduced)
        for reduced, complete in zip(batch.rows, self.full.rows, strict=True):
            self.assertEqual(tuple(reduced.codes), ("final", "merge"))
            self.assertEqual(reduced.codes["final"], complete.codes["final"])
            self.assertEqual(reduced.codes["merge"], complete.codes["merge"])
            self.assertEqual(reduced.outputs["merge"], complete.outputs["merge"])
            self.assertEqual(reduced.selected_outputs, ("final", "merge"))

    def test_shared_node_runs_once_and_evidence_covers_only_active_signals(self):
        import quantforge.kernel.executor as module
        visits = {}
        original = module.apply

        def counting(step, inputs):
            visits[step.node.name] = visits.get(step.node.name, 0) + 1
            return original(step, inputs)

        module.apply = counting
        try:
            batch = Runner(self.model, ("final", "merge")).run_batch(self.samples)
        finally:
            module.apply = original
        self.assertTrue(all(count == len(self.samples) for count in visits.values()))
        active = set(select_outputs(self.model, ("final", "merge")).active)
        self.assertEqual(set(batch.saturation), active)
        # Evidence values are identical to the full run for every active signal
        for name in active:
            self.assertEqual(batch.saturation[name], self.full.saturation[name])

    def test_inactive_inputs_are_not_encoded(self):
        # A single-input identity graph: the only input is active and gets encoded.
        from quantforge.quant import IntModel
        model = IntModel.from_dict({
            "name": "identity", "graph_digest": "1" * 64, "calibration_digest": "2" * 64,
            "scheme": "symmetric-int8", "rounding": "nearest-even",
            "inputs": [{"id": "x", "width": 3}], "outputs": ["y"],
            "scales": {"x": 0.5, "y": 1.0},
            "nodes": [{"id": "y", "op": "identity", "width": 3, "inputs": ["x"]}],
        })
        run = Runner(model, ("y",)).run([1.0, -1.0, 0.5], trace=True)
        self.assertEqual(tuple(run.codes), ("y",))
        self.assertEqual(set(run.saturation), {"x", "y"})

    def test_codes_mode_and_empty_batch(self):
        coded = [{"features": [1, 2, 3], "residual": [1, 2]}]
        run = Runner(self.model, ("merge",)).run_codes(coded[0], trace=True)
        self.assertEqual(tuple(run.codes), ("merge",))
        empty = Runner(self.model, ("merge",)).run_batch(())
        self.assertTrue(empty.reduced)
        self.assertEqual(set(empty.saturation),
                         set(select_outputs(self.model, ("merge",)).active))
        self.assertTrue(all(stats.values == 0 for stats in empty.saturation.values()))

    def test_trace_covers_only_active_signals_with_full_run_values(self):
        sample = self.samples[0]
        reduced = Runner(self.model, ("merge",)).run(sample, trace=True)
        active = set(select_outputs(self.model, ("merge",)).active)
        self.assertIsNotNone(reduced.trace)
        self.assertEqual(set(reduced.trace), active)
        self.assertNotIn("joined", reduced.trace)
        self.assertNotIn("final", reduced.trace)
        full = Runner(self.model).run(sample, trace=True)
        for name in active:
            self.assertEqual(reduced.trace[name], full.trace[name])

    def test_full_runner_keeps_v1_shape(self):
        batch = Runner(self.model).run_batch(self.samples[:1])
        self.assertEqual(batch.selected_outputs, ())
        self.assertFalse(batch.reduced)
        record = ExecutionRecord.from_batch(batch)
        self.assertNotIn("selected_outputs", record.to_dict())
        self.assertEqual(set(record.saturation), set(self.model.widths))


class ReducedRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph, cls.model = _compiled_model()
        cls.samples = tuple(sample.inputs for sample in read_samples(EVAL))

    def _record(self, outputs):
        return ExecutionRecord.from_batch(Runner(self.model, outputs).run_batch(self.samples))

    def test_round_trip_preserves_identity_selection_and_coverage(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reduced.qf"
            record = self._record(("merge",))
            digest = save_execution(path, record)
            envelope = json.loads(path.read_bytes())
            self.assertEqual(envelope["digest"], content_digest(envelope["payload"]))
            self.assertEqual(envelope["payload"]["selected_outputs"], ["merge"])
            reopened = load_execution(path, self.model)
            self.assertEqual(reopened.digest, digest)
            self.assertEqual(reopened.model_digest, self.model.digest)
            self.assertEqual(reopened.selected_outputs, ("merge",))
            self.assertTrue(reopened.reduced)
            expected = set(select_outputs(self.model, ("merge",)).active)
            self.assertEqual(set(reopened.saturation), expected)
            # Reopening without a model still validates digest and schema
            self.assertEqual(load_execution(path).selected_outputs, ("merge",))

    def test_full_v1_record_has_no_selection_field(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "full.qf"
            record = ExecutionRecord.from_batch(Runner(self.model).run_batch(self.samples))
            save_execution(path, record)
            payload = json.loads(path.read_bytes())["payload"]
            self.assertNotIn("selected_outputs", payload)
            reopened = load_execution(path, self.model)
            self.assertEqual(reopened.selected_outputs, ())
            self.assertFalse(reopened.reduced)

    def test_tampered_coverage_and_selection_are_rejected(self):
        record = self._record(("merge",))
        # joined/final are not ancestors of merge, so their counters are extra
        extra = record.to_dict()
        extra["saturation"]["joined"] = {"values": 16, "below": 0, "above": 0}
        self._assert_rejected(extra, "coverage")
        # selected_outputs adds an output the rows do not carry (key mismatch)
        missing = record.to_dict()
        missing["selected_outputs"] = ["merge", "final"]
        self._assert_rejected(missing, "coverage")
        # selected_outputs names an undeclared signal; the row key mismatch is
        # caught first, and the declaration itself is rejected in check_model
        unknown = record.to_dict()
        unknown["selected_outputs"] = ["nope"]
        unknown["rows"][0]["codes"] = {"nope": unknown["rows"][0]["codes"]["merge"]}
        unknown["rows"][0]["outputs"] = {"nope": unknown["rows"][0]["outputs"]["merge"]}
        self._assert_rejected(unknown, "coverage")
        # Wrong saturation denominator
        bad_denom = record.to_dict()
        bad_denom["saturation"]["merge"]["values"] += 1
        self._assert_rejected(bad_denom, "coverage")

    def test_in_memory_row_order_is_enforced_against_selection(self):
        # Canonical JSON cannot encode key order, so construct an inconsistent
        # record directly and confirm check_model enforces the requested order.
        from quantforge.portable.execution import ResultRow
        good = self._record(("merge", "final"))
        reversed_rows = tuple(
            ResultRow({name: row.codes[name] for name in ("final", "merge")},
                      {name: row.outputs[name] for name in ("final", "merge")})
            for row in good.rows)
        inconsistent = ExecutionRecord(good.model_digest, reversed_rows,
                                       good.saturation, ("merge", "final"))
        with self.assertRaisesRegex(QuantForgeError, "selected_outputs order"):
            inconsistent.check_model(self.model)

    def test_undeclared_selected_output_rejected_against_model(self):
        from quantforge.portable.execution import ResultRow
        good = self._record(("merge",))
        rows = tuple(ResultRow({"nope": row.codes["merge"]},
                               {"nope": row.outputs["merge"]}) for row in good.rows)
        bogus = ExecutionRecord(good.model_digest, rows, good.saturation, ("nope",))
        with self.assertRaisesRegex(QuantForgeError, "not a declared output"):
            bogus.check_model(self.model)

    def _assert_rejected(self, payload, code):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tampered.qf"
            write_document(path, {"version": 1, "kind": "quantforge.execution",
                                  "digest": content_digest(payload), "payload": payload})
            with self.assertRaisesRegex(QuantForgeError, code):
                load_execution(path, self.model)

    def test_wrong_model_identity_rejected(self):
        record = self._record(("merge",))
        payload = record.to_dict()
        payload["model_digest"] = "a" * 64
        with TemporaryDirectory() as directory:
            path = Path(directory) / "identity.qf"
            write_document(path, {"version": 1, "kind": "quantforge.execution",
                                  "digest": content_digest(payload), "payload": payload})
            with self.assertRaisesRegex(QuantForgeError, "model-identity"):
                load_execution(path, self.model)


class CliSelectionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cal = self.root / "cal.qf"
        self.model = self.root / "model.qf"
        self.result = self.root / "run.qf"
        calibrate_file(GRAPH, TRAIN, self.cal)
        compile_file(GRAPH, self.cal, self.model)

    def _run(self, *extra, output=True):
        command = [sys.executable, "-m", "quantforge", "run", str(self.model), str(EVAL)]
        if output:
            command += ["-o", str(self.result)]
        command += extra
        return subprocess.run(command, capture_output=True, text=True)

    def test_cli_reduced_execution_round_trip(self):
        process = self._run("--select-output", "merge")
        self.assertEqual(process.returncode, 0, process.stderr)
        record = load_execution(self.result, load_model(self.model))
        self.assertEqual(record.selected_outputs, ("merge",))
        self.assertEqual(tuple(record.rows[0].codes), ("merge",))

    def test_cli_request_order_with_repeated_flag(self):
        process = self._run("--select-output", "final", "--select-output", "merge")
        self.assertEqual(process.returncode, 0, process.stderr)
        payload = json.loads(self.result.read_bytes())["payload"]
        # The selection order is stored explicitly; canonical JSON sorts row keys,
        # so the request order is recovered through the model-aware reader.
        self.assertEqual(payload["selected_outputs"], ["final", "merge"])
        record = load_execution(self.result, load_model(self.model))
        self.assertTrue(all(tuple(row.codes) == ("final", "merge") for row in record.rows))

    def test_cli_reverse_request_order_round_trips(self):
        # Reverse of the model declaration order proves order is not alphabetical.
        process = self._run("--select-output", "merge", "--select-output", "final")
        self.assertEqual(process.returncode, 0, process.stderr)
        record = load_execution(self.result, load_model(self.model))
        self.assertEqual(record.selected_outputs, ("merge", "final"))
        self.assertTrue(all(tuple(row.codes) == ("merge", "final") for row in record.rows))

    def test_cli_unknown_output_exits_two(self):
        process = self._run("--select-output", "nope")
        self.assertEqual(process.returncode, 2)
        self.assertIn("not a declared output", process.stderr)

    def test_cli_full_run_payload_unchanged(self):
        process = self._run()
        self.assertEqual(process.returncode, 0, process.stderr)
        payload = json.loads(self.result.read_bytes())["payload"]
        self.assertNotIn("selected_outputs", payload)

    def test_workflow_entry_point_selection(self):
        record = execute_file(self.model, EVAL, self.result, selected_outputs=("merge",))
        self.assertEqual(record.selected_outputs, ("merge",))
        self.assertEqual(load_execution(self.result, load_model(self.model)).selected_outputs,
                         ("merge",))


if __name__ == "__main__":
    unittest.main()
