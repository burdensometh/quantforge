
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from quantforge.compare import load_report, select_fallback
from quantforge.graph import QuantForgeError
from quantforge.graph.contracts import content_digest
from quantforge.kernel import Runner
from quantforge.portable import load_execution, load_graph, load_model, save_model
from quantforge.portable.io import write_document
from quantforge.workflow import calibrate_file, check_chain, compare_file, compile_file, execute_file


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
GRAPH = FIXTURES / "branch.json"
TRAIN = FIXTURES / "calibration.jsonl"
EVAL = FIXTURES / "evaluation.jsonl"


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cal = self.root / "cal.qf"
        self.model = self.root / "model.qf"
        self.report = self.root / "report.qf"
        self.result = self.root / "run.qf"
        self.state = calibrate_file(GRAPH, TRAIN, self.cal)
        self.built = compile_file(GRAPH, self.cal, self.model).model

    def test_round_trip_all_products(self):
        execution = execute_file(self.model, EVAL, self.result)
        report = compare_file(GRAPH, self.model, EVAL, self.report, calibration_path=self.cal)
        chain = check_chain(GRAPH, self.model, calibration_path=self.cal, report_path=self.report,
                            execution_path=self.result, recompile=True)
        self.assertEqual(chain.report.digest, report.digest)
        self.assertEqual(chain.execution.digest, execution.digest)
        self.assertEqual(chain.model.digest, self.built.digest)
        self.assertTrue(chain.report.passed)
        self.assertGreater(chain.execution.saturation["features"].above, 0)
        for path in (self.cal, self.model, self.result, self.report):
            envelope = json.loads(path.read_bytes())
            self.assertEqual(envelope["version"], 1)
            self.assertEqual(envelope["digest"], content_digest(envelope["payload"]))

    def test_deterministic_original_v1_writer(self):
        copy = self.root / "repeat.qf"
        save_model(copy, load_model(self.model))
        self.assertEqual(copy.read_bytes(), self.model.read_bytes())

    def test_tamper_then_bad_contract_with_valid_checksum(self):
        env = json.loads(self.model.read_bytes())
        env["payload"]["nodes"][0]["dense"]["weights"][0][0] = -128
        write_document(self.model, env)
        with self.assertRaisesRegex(QuantForgeError, "checksum"):
            load_model(self.model)
        env["digest"] = content_digest(env["payload"])
        write_document(self.model, env)
        with self.assertRaisesRegex(QuantForgeError, "bounds"):
            load_model(self.model)

    def test_abort_publication_preserves_published_bytes(self):
        def stop(stage, target, staged):
            self.assertEqual(stage, "before-replace")
            self.assertEqual(target, self.model)
            self.assertTrue(staged.is_file())
            raise InterruptedError("controlled write abort")

        before = self.model.read_bytes()
        with self.assertRaises(InterruptedError):
            save_model(self.model, self.built, hook=stop)
        self.assertEqual(before, self.model.read_bytes())
        self.assertEqual(load_model(self.model).digest, self.built.digest)
        self.assertEqual(list(self.root.glob(".model.qf.*.tmp")), [])

    def test_strict_limit_exit_keeps_report(self):
        limits = self.root / "limits.json"
        write_document(limits, {"final": 0})
        process = subprocess.run([sys.executable, "-m", "quantforge", "compare", str(GRAPH),
                                  str(self.model), str(EVAL), "--limits", str(limits),
                                  "-o", str(self.report)], capture_output=True)
        self.assertEqual(process.returncode, 3, process.stderr)
        report = load_report(self.report, self.built)
        self.assertIn("final", report.violations)

    def test_empty_report_and_execution_roundtrip(self):
        empty = FIXTURES / "empty.jsonl"
        execute_file(self.model, empty, self.result)
        compare_file(GRAPH, self.model, empty, self.report)
        self.assertEqual(load_execution(self.result, self.built).rows, ())
        report = load_report(self.report, self.built)
        self.assertFalse(report.passed)
        self.assertTrue(all(layer.errors.maximum is None for layer in report.layers))

    def test_wrong_calibration_generation_is_rejected(self):
        second = self.root / "second.qf"
        calibrate_file(GRAPH, EVAL, second)
        with self.assertRaisesRegex(QuantForgeError, "calibration-identity"):
            check_chain(GRAPH, self.model, calibration_path=second)

    def test_input_and_output_cannot_alias(self):
        with self.assertRaisesRegex(QuantForgeError, "would replace"):
            execute_file(self.model, EVAL, self.model)

    def test_evaluation_limits_select_only_over_limit_dense_layers(self):
        limits = self.root / "limits.json"
        write_document(limits, {"left": 0.5})
        report = compare_file(GRAPH, self.model, EVAL, self.report, limits={"left": 0.5},
                              calibration_path=self.cal)
        self.assertEqual(report.violations, ("left",))
        self.assertEqual(report.fallback_layers, ())
        candidate = load_model(self.model)
        self.assertEqual(select_fallback(load_graph(GRAPH), candidate, report), ("left",))

    def test_fallback_compile_from_report_and_reopens(self):
        limits = self.root / "limits.json"
        write_document(limits, {"left": 0.5})
        compare_file(GRAPH, self.model, EVAL, self.report, limits={"left": 0.5},
                     calibration_path=self.cal)
        fallback = self.root / "fallback.qf"
        compiled = compile_file(GRAPH, self.cal, fallback, fallback_report=self.report)
        self.assertEqual(compiled.facts.float_fallback, ("left",))
        self.assertNotEqual(compiled.model.digest, self.built.digest)
        reopened = load_model(fallback)
        self.assertEqual(reopened.digest, compiled.model.digest)
        self.assertIsNotNone(reopened.node("left").dense.fallback)
        self.assertIsNone(reopened.node("right").dense.fallback)
        execution = execute_file(fallback, EVAL, self.root / "fallback-run.qf")
        self.assertEqual(load_model(fallback).node("left").dense.fallback.weights,
                         load_graph(GRAPH).nodes[0].weights.channels())
        chain = check_chain(GRAPH, fallback, calibration_path=self.cal,
                            execution_path=self.root / "fallback-run.qf", recompile=True)
        self.assertEqual(chain.model.digest, compiled.model.digest)
        self.assertEqual(execution.rows[0].outputs["final"],
                         Runner(reopened).run({"features": [0, 0, 0],
                                               "residual": [0, 0]}).outputs["final"])

    def test_plain_model_report_unchanged_without_fallback(self):
        fallback = self.root / "fallback.qf"
        compiled = compile_file(GRAPH, self.cal, fallback)
        self.assertEqual(compiled.model.digest, self.built.digest)
        self.assertEqual(fallback.read_bytes(), self.model.read_bytes())

    def test_fallback_report_lists_actual_layers_and_rejects_other_model(self):
        limits = self.root / "limits.json"
        write_document(limits, {"left": 0.5})
        plain = compare_file(GRAPH, self.model, EVAL, self.report, limits={"left": 0.5},
                             calibration_path=self.cal)
        fallback = self.root / "fallback.qf"
        compile_file(GRAPH, self.cal, fallback, fallback_report=self.report)
        model = load_model(fallback)
        report = compare_file(GRAPH, fallback, EVAL, self.root / "fallback-report.qf",
                              limits={"left": 0.5}, calibration_path=self.cal)
        self.assertEqual(report.fallback_layers, ("left",))
        self.assertEqual(plain.fallback_layers, ())
        stored = load_report(self.root / "fallback-report.qf", model)
        self.assertEqual(stored.fallback_layers, ("left",))
        with self.assertRaisesRegex(QuantForgeError, "model-identity"):
            stored.check_model(self.built)
        self.assertNotIn("fallback_layers", plain.to_dict())

    def test_stored_baseline_package_keeps_original_output(self):
        baseline = Path("/tmp/s11-quantforge-baseline.L6X1Hi/demo/model.qf")
        if not baseline.exists():
            self.skipTest("baseline package is unavailable")
        model = load_model(baseline)
        self.assertEqual(model.digest, self.built.digest)
        self.assertTrue(all(node.dense.fallback is None for node in model.nodes if node.dense))
        execution = load_execution("/tmp/s11-quantforge-baseline.L6X1Hi/demo/execution.qf", model)
        fresh = execute_file(baseline, EVAL, None)
        self.assertEqual(tuple(row.codes for row in execution.rows),
                         tuple(row.codes for row in fresh.rows))
