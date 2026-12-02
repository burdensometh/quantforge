import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from quantforge.calibrate import read_samples
from quantforge.calibrate.samples import EMPTY_EVALUATION_PREFIX, evaluation_prefix
from quantforge.compare import Evidence, load_report
from quantforge.graph import QuantForgeError
from quantforge.graph.contracts import content_digest
from quantforge.portable import load_calibration, load_model
from quantforge.portable.io import write_document
from quantforge.quant import compile_model
from quantforge.workflow import calibrate_file, compare_file, compile_file


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
GRAPH = FIXTURES / "branch.json"
TRAIN = FIXTURES / "calibration.jsonl"
EVAL = FIXTURES / "evaluation.jsonl"
EMPTY = FIXTURES / "empty.jsonl"


class PrecisionGateTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cal = self.root / "cal.qf"
        self.model = self.root / "model.qf"
        self.report = self.root / "report.qf"
        self.reordered = self.root / "reordered.jsonl"
        self.reordered.write_bytes(b"".join(reversed(EVAL.read_bytes().splitlines(keepends=True))))
        calibrate_file(GRAPH, TRAIN, self.cal)
        compile_file(GRAPH, self.cal, self.model)
        self.evidence_report = compare_file(GRAPH, self.model, EVAL, self.report,
                                            calibration_path=self.cal)

    def test_report_records_matching_provenance(self):
        report = load_report(self.report, load_model(self.model))
        self.assertIsInstance(report.evidence, Evidence)
        calibration = report.evidence
        self.assertEqual(calibration.calibration_digest, load_model(self.model).calibration_digest)
        from quantforge.calibrate import read_samples
        expected = evaluation_prefix(read_samples(EVAL))
        self.assertEqual(calibration.evaluation_prefix, expected)
        self.assertTrue(report.passed)

    def test_prefix_chains_order_and_identity(self):
        from quantforge.calibrate import Sample
        rows = (Sample({"features": [0, 0, 0], "residual": [0, 0]}, None),
                Sample({"features": [1, -2, 0.5], "residual": [0.25, -1]}, None))
        self.assertEqual(evaluation_prefix(()), EMPTY_EVALUATION_PREFIX)
        self.assertNotEqual(evaluation_prefix(rows), evaluation_prefix(tuple(reversed(rows))))
        with_ids = (Sample(rows[0].inputs, "a"), Sample(rows[1].inputs, "b"))
        self.assertNotEqual(evaluation_prefix(rows), evaluation_prefix(with_ids))

    def test_gate_passes_and_publishes_candidate(self):
        target = self.root / "released.qf"
        compilation = compile_file(GRAPH, self.cal, target,
                                   gate_report_path=self.report, gate_samples_path=EVAL)
        self.assertEqual(load_model(target).digest, compilation.model.digest)
        self.assertEqual(load_model(target).digest, load_model(self.model).digest)

    def test_same_package_different_ordered_feed_is_rejected(self):
        target = self.root / "released.qf"
        with self.assertRaisesRegex(QuantForgeError, "different ordered input feed"):
            compile_file(GRAPH, self.cal, target,
                         gate_report_path=self.report, gate_samples_path=self.reordered)
        self.assertFalse(target.exists())

    def test_same_graph_different_package_report_is_rejected(self):
        other_cal = self.root / "other-cal.qf"
        other_model = self.root / "other.qf"
        other_report = self.root / "other-report.qf"
        calibrate_file(GRAPH, EVAL, other_cal)
        compile_file(GRAPH, other_cal, other_model)
        compare_file(GRAPH, other_model, EVAL, other_report, calibration_path=other_cal)
        target = self.root / "released.qf"
        with self.assertRaisesRegex(QuantForgeError, "different model"):
            compile_file(GRAPH, self.cal, target,
                         gate_report_path=other_report, gate_samples_path=EVAL)
        self.assertFalse(target.exists())

    def test_wrong_calibration_generation_is_rejected(self):
        # check_gate binds three identities independently. A candidate built
        # from a different calibration generation cannot use this report,
        # whether the mismatch is seen against the statistics or the evidence.
        from quantforge.calibrate import CalibrationSession
        from quantforge.portable import load_graph
        graph = load_graph(GRAPH)
        recorded = load_calibration(self.cal, graph)
        candidate = compile_model(graph, recorded).model
        foreign_session = CalibrationSession(graph)
        foreign_session.observe_all(tuple(read_samples(EVAL)))
        foreign = foreign_session.freeze()
        report = load_report(self.report)
        prefix = evaluation_prefix(read_samples(EVAL))
        with self.assertRaisesRegex(QuantForgeError, "statistics did not compile"):
            report.check_gate(candidate, foreign, prefix)

    def test_evidence_calibration_digest_is_bound_to_package(self):
        # A report whose evidence names another generation, presented with the
        # package that generation actually compiles, must be provenance-rejected.
        from quantforge.calibrate import CalibrationSession
        from quantforge.portable import load_graph
        from quantforge.compare import compare
        graph = load_graph(GRAPH)
        foreign_session = CalibrationSession(graph)
        foreign_session.observe_all(tuple(read_samples(EVAL)))
        foreign_stats = foreign_session.freeze()
        foreign_model = compile_model(graph, foreign_stats).model
        report = compare(graph, foreign_model,
                         (sample.inputs for sample in read_samples(EVAL)),
                         calibration=foreign_stats,
                         evaluation_prefix=evaluation_prefix(read_samples(EVAL)))
        # Swap in the original report's evidence (a foreign generation digest)
        # while keeping the foreign package identity consistent.
        from dataclasses import replace
        mixed = replace(report, evidence=replace(report.evidence,
                                                 calibration_digest=load_calibration(self.cal).digest))
        prefix = evaluation_prefix(read_samples(EVAL))
        with self.assertRaisesRegex(QuantForgeError, "calibration generation"):
            mixed.check_gate(foreign_model, foreign_stats, prefix)

    def test_limit_violation_fails_gate(self):
        limits = self.root / "limits.json"
        write_document(limits, {"final": 0})
        failing = self.root / "failing.qf"
        report = compare_file(GRAPH, self.model, EVAL, failing,
                              limits={"final": 0.0}, calibration_path=self.cal)
        self.assertFalse(report.passed)
        target = self.root / "released.qf"
        with self.assertRaisesRegex(QuantForgeError, "precision limits"):
            compile_file(GRAPH, self.cal, target,
                         gate_report_path=failing, gate_samples_path=EVAL)
        self.assertFalse(target.exists())

    def test_legacy_report_loads_but_cannot_release(self):
        legacy = self.root / "legacy.qf"
        compare_file(GRAPH, self.model, EVAL, legacy)
        report = load_report(legacy, load_model(self.model))
        self.assertIsNone(report.evidence)
        target = self.root / "released.qf"
        with self.assertRaisesRegex(QuantForgeError, "no calibration or evaluation source"):
            compile_file(GRAPH, self.cal, target,
                         gate_report_path=legacy, gate_samples_path=EVAL)
        self.assertFalse(target.exists())

    def test_failed_gate_preserves_published_package(self):
        before = self.model.read_bytes()
        with self.assertRaises(QuantForgeError):
            compile_file(GRAPH, self.cal, self.model,
                         gate_report_path=self.report, gate_samples_path=self.reordered)
        self.assertEqual(self.model.read_bytes(), before)
        self.assertEqual(load_model(self.model).digest, self.evidence_report.model_digest)
        self.assertEqual(list(self.root.glob(".model.qf.*.tmp")), [])

    def test_re_evaluation_with_matching_evidence_releases(self):
        with self.assertRaises(QuantForgeError):
            compile_file(GRAPH, self.cal, self.model,
                         gate_report_path=self.report, gate_samples_path=self.reordered)
        fresh = self.root / "fresh.qf"
        compare_file(GRAPH, self.model, EVAL, fresh, calibration_path=self.cal)
        compile_file(GRAPH, self.cal, self.model,
                     gate_report_path=fresh, gate_samples_path=EVAL)
        self.assertEqual(load_model(self.model).digest, self.evidence_report.model_digest)

    def test_forged_evidence_digests_are_rejected(self):
        for field, expected in (("calibration_digest", "calibration generation"),
                                ("evaluation_prefix", "different ordered input feed")):
            env = json.loads(self.report.read_bytes())
            env["payload"]["evidence"][field] = "ab" * 32
            env["digest"] = content_digest(env["payload"])
            forged = self.root / f"forged-{field}.qf"
            write_document(forged, env)
            target = self.root / f"released-{field}.qf"
            with self.assertRaisesRegex(QuantForgeError, expected):
                compile_file(GRAPH, self.cal, target,
                             gate_report_path=forged, gate_samples_path=EVAL)
            self.assertFalse(target.exists())

    def test_gate_requires_both_arguments(self):
        target = self.root / "released.qf"
        with self.assertRaisesRegex(QuantForgeError, "needs both a report and an evaluation feed"):
            compile_file(GRAPH, self.cal, target, gate_report_path=self.report)
        self.assertFalse(target.exists())

    def test_gate_disabled_keeps_original_entry_working(self):
        target = self.root / "plain.qf"
        compilation = compile_file(GRAPH, self.cal, target)
        self.assertEqual(load_model(target).digest, compilation.model.digest)

    def test_cli_gate_success_and_failure(self):
        target = self.root / "cli.qf"
        ok = subprocess.run([sys.executable, "-m", "quantforge", "compile", str(GRAPH),
                             str(self.cal), "-o", str(target), "--gate-report", str(self.report),
                             "--gate-samples", str(EVAL)], capture_output=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertTrue(json.loads(ok.stdout)["gate"])
        bad = subprocess.run([sys.executable, "-m", "quantforge", "compile", str(GRAPH),
                              str(self.cal), "-o", str(self.root / "cli-bad.qf"),
                              "--gate-report", str(self.report),
                              "--gate-samples", str(self.reordered)], capture_output=True)
        self.assertEqual(bad.returncode, 2, bad.stdout)
        self.assertIn("different ordered input feed", bad.stderr.decode())
        self.assertFalse((self.root / "cli-bad.qf").exists())

    def test_empty_feed_cannot_carry_evidence(self):
        empty_report = self.root / "empty-report.qf"
        with self.assertRaisesRegex(QuantForgeError, "evidence requires"):
            compare_file(GRAPH, self.model, EMPTY, empty_report, calibration_path=self.cal)


if __name__ == "__main__":
    unittest.main()
