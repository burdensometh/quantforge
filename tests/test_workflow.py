
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from quantforge.calibrate import read_samples
from quantforge.compare import load_report
from quantforge.compare.replay import replay
from quantforge.graph import QuantForgeError
from quantforge.graph.contracts import content_digest
from quantforge.portable import load_execution, load_graph, load_model, save_model
from quantforge.portable.io import read_document, write_document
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

    def test_default_compare_stays_v1_absolute(self):
        compare_file(GRAPH, self.model, EVAL, self.report, calibration_path=self.cal)
        envelope = json.loads(self.report.read_bytes())
        self.assertEqual(envelope["version"], 1)
        self.assertNotIn("relative_floor", envelope["payload"])
        self.assertTrue(all("relative" not in layer for layer in envelope["payload"]["layers"]))

    def test_relative_report_records_floor_limits_and_identity(self):
        limits = self.root / "relative.json"
        write_document(limits, {"final": 0.5})
        report = compare_file(GRAPH, self.model, EVAL, self.report, calibration_path=self.cal,
                              relative_floor=1e-3, relative_limits=read_document(limits))
        envelope = json.loads(self.report.read_bytes())
        self.assertEqual(envelope["version"], 2)
        self.assertEqual(envelope["payload"]["relative_floor"], 1e-3)
        self.assertEqual(report.relative_floor, 1e-3)
        final = next(layer for layer in report.layers if layer.name == "final")
        self.assertIsNotNone(final.relative)
        self.assertEqual(final.relative.limit, 0.5)
        self.assertIn("final", report.violations)
        self.assertFalse(report.passed)
        reopened = load_report(self.report, self.built)
        self.assertEqual(reopened.relative_floor, 1e-3)
        self.assertEqual(reopened.relative_limits, {"final": 0.5})
        self.assertEqual(reopened.digest, report.digest)

    def test_relative_floor_only_writes_v2_without_limits(self):
        report = compare_file(GRAPH, self.model, EVAL, self.report, relative_floor=1e-2)
        self.assertEqual(json.loads(self.report.read_bytes())["version"], 2)
        self.assertTrue(all(layer.relative is not None for layer in report.layers))
        self.assertTrue(all(layer.relative.limit is None for layer in report.layers))
        self.assertEqual(report.relative_limits, {})

    def test_relative_statistics_use_elementwise_denominator(self):
        zero_row = self.root / "zero.jsonl"
        zero_row.write_bytes(b'{"features":[0,0,0],"residual":[0,0]}\n')
        report = compare_file(GRAPH, self.model, zero_row, None, relative_floor=1e-2)
        features = next(layer for layer in report.layers if layer.name == "features")
        self.assertIsNotNone(features.relative)
        self.assertEqual(features.relative.errors.values, features.errors.values)
        self.assertGreaterEqual(features.relative.errors.maximum, features.errors.maximum)

    def test_empty_relative_report_has_null_statistics(self):
        empty = FIXTURES / "empty.jsonl"
        report = compare_file(GRAPH, self.model, empty, self.report, relative_floor=1e-6)
        self.assertEqual(json.loads(self.report.read_bytes())["version"], 2)
        for layer in report.layers:
            self.assertEqual(layer.relative.errors.values, 0)
            self.assertIsNone(layer.relative.errors.maximum)

    def test_relative_limits_require_positive_floor(self):
        limits = self.root / "relative.json"
        write_document(limits, {"final": 0.5})
        with self.assertRaisesRegex(QuantForgeError, "relative_floor"):
            compare_file(GRAPH, self.model, EVAL, None, relative_limits=read_document(limits))
        with self.assertRaisesRegex(QuantForgeError, "positive"):
            compare_file(GRAPH, self.model, EVAL, None, relative_floor=0)

    def test_relative_replay_detects_floor_drift(self):
        report = compare_file(GRAPH, self.model, EVAL, self.report, calibration_path=self.cal,
                              relative_floor=1e-3)
        envelope = json.loads(self.report.read_bytes())
        envelope["payload"]["relative_floor"] = 0.25
        envelope["digest"] = content_digest(envelope["payload"])
        write_document(self.report, envelope)
        altered = load_report(self.report, self.built)
        self.assertEqual(altered.relative_floor, 0.25)
        replayed = replay(load_graph(GRAPH), self.built, altered, tuple(read_samples(EVAL)),
                          calibration=self.state, max_differences=1)
        self.assertFalse(replayed.matched)
        self.assertEqual(len(replayed.first), 1)
        self.assertTrue(replayed.first[0].path.endswith(".relative.errors"))
        self.assertNotEqual(replayed.first[0].recorded, replayed.first[0].replayed)

    def test_relative_limits_reject_unknown_signal(self):
        with self.assertRaisesRegex(QuantForgeError, "relative_limits"):
            compare_file(GRAPH, self.model, EVAL, None, relative_floor=1e-3,
                         relative_limits={"absent": 0.1})

    def test_replay_recomputes_relative_report(self):
        report = compare_file(GRAPH, self.model, EVAL, self.report, calibration_path=self.cal,
                              relative_floor=1e-2)
        fresh = check_chain(GRAPH, self.model, calibration_path=self.cal,
                            report_path=self.report)
        self.assertEqual(fresh.report.digest, report.digest)
        replayed = replay(load_graph(GRAPH), self.built, report,
                          tuple(read_samples(EVAL)), calibration=self.state)
        self.assertTrue(replayed.matched, replayed.first)

