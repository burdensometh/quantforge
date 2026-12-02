
"""Tests for non-negative integer sample weights and weighted quantiles.

The contract under test:

* sample rows may carry a non-negative integer ``weight``; bad weights are
  rejected and never leave a partial observation;
* each layer's observations are counted with repetition by row weight and
  the activation bound is the weighted absolute quantile at the given level
  (first cumulative weight reaching the level);
* comparison mean and RMS are weight-computed from the same weight set;
* zero-weight rows contribute nothing and a calibration with no positive
  weight cannot compile;
* feeds without weights keep the exact v1 statistics and artifacts.
"""

from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from quantforge.calibrate import (CalibrationSession, Sample, read_samples,
                                  weighted_abs_quantile, weighted_quantile)
from quantforge.calibrate.scan import scan_feed
from quantforge.compare import compare, load_report, save_report
from quantforge.graph import QuantForgeError
from quantforge.portable import load_calibration, load_graph, open_checkpoint, save_calibration
from quantforge.quant import compile_model
from quantforge.workflow import calibrate_file, compare_file, compile_file

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
GRAPH = FIXTURES / "branch.json"
WEIGHTED = FIXTURES / "agent_weighted_calibration.jsonl"
SRC = FIXTURES.parent / "src"


class WeightedQuantileTests(unittest.TestCase):
    def test_first_cumulative_reaches_level(self):
        # Hand-built features scenario from fixtures/agent_weighted_calibration.jsonl:
        # row w=1 [10,0,0], row w=3 [0,0,2], row w=0 [-4,4,0] (inert).
        pairs = [(10.0, 1), (0.0, 1), (0.0, 1),
                 (0.0, 3), (0.0, 3), (2.0, 3),
                 (4.0, 0), (4.0, 0), (0.0, 0)]
        self.assertEqual(weighted_abs_quantile(pairs, 1.0), 10.0)
        self.assertEqual(weighted_abs_quantile(pairs, 0.9), 2.0)
        self.assertEqual(weighted_abs_quantile(pairs, 0.5), 0.0)
        self.assertEqual(weighted_abs_quantile(pairs, 0.99), 10.0)

    def test_unit_weights_match_sorted_order_statistic(self):
        self.assertEqual(weighted_abs_quantile([(1, 1), (2, 1), (3, 1), (4, 1)], 0.5), 2.0)
        self.assertEqual(weighted_abs_quantile([(1, 1), (2, 1), (3, 1), (4, 1)], 0.25), 1.0)
        self.assertEqual(weighted_abs_quantile([(1, 1), (2, 1), (3, 1), (4, 1)], 1.0), 4.0)

    def test_weights_change_the_landing_value(self):
        # value 1 has weight 1, value 2 has weight 9: half the total is
        # already exceeded at value 2.
        self.assertEqual(weighted_abs_quantile([(1, 1), (2, 9)], 0.5), 2.0)
        # Reverse concentration: value 1 carries the mass.
        self.assertEqual(weighted_abs_quantile([(1, 9), (2, 1)], 0.5), 1.0)

    def test_zero_weight_rows_are_ignored(self):
        pairs = [(100.0, 0), (100.0, 0), (1.0, 2)]
        self.assertEqual(weighted_abs_quantile(pairs, 0.5), 1.0)

    def test_parallel_sequence_form_uses_absolute_values(self):
        # Per-value weights: abs values (10,w1),(0,w1),(2,w3),(4,w0).
        values = [-10, 0, 2, -4]
        weights = [1, 1, 3, 0]
        self.assertEqual(weighted_quantile(values, weights, 0.5), 2.0)
        self.assertEqual(weighted_quantile(values, weights, 0.9), 10.0)
        self.assertEqual(weighted_quantile(values, weights, 1.0), 10.0)
        with self.assertRaises(QuantForgeError):
            weighted_quantile([1, 2], [1, -1], 0.5)
        with self.assertRaises(QuantForgeError):
            weighted_quantile([1, 2], [1], 0.5)

    def test_no_positive_weight_is_an_error(self):
        with self.assertRaisesRegex(QuantForgeError, "empty-weights"):
            weighted_abs_quantile([(1.0, 0), (2.0, 0)], 0.9)

    def test_quantile_level_must_be_fraction(self):
        for bad in (0.0, -0.1, 1.01, "0.9", float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(QuantForgeError):
                weighted_abs_quantile([(1.0, 1)], bad)


class WeightParsingTests(unittest.TestCase):
    def test_id_inputs_form_carries_weight(self):
        sample = Sample.from_value(
            {"id": "row", "inputs": {"features": [1, 2, 3], "residual": [0, 0]}, "weight": 2},
            "test")
        self.assertEqual(sample.reference, "row")
        self.assertEqual(sample.weight, 2)

    def test_port_keyed_form_strips_reserved_weight_key(self):
        sample = Sample.from_value(
            {"features": [1, 2, 3], "residual": [0, 0], "weight": 4}, "test")
        self.assertEqual(sample.weight, 4)
        self.assertEqual(set(sample.inputs), {"features", "residual"})
        graph = load_graph(GRAPH)
        # The cleaned inputs bind and evaluate.
        from quantforge.graph import evaluate
        evaluate(graph, sample.inputs)

    def test_ordinary_rows_have_no_weight(self):
        sample = Sample.from_value({"features": [0, 0, 0], "residual": [0, 0]}, "test")
        self.assertIsNone(sample.weight)
        vector_row = Sample.from_value([0, 0, 0], "test")
        self.assertIsNone(vector_row.weight)

    def test_bad_weights_are_rejected_at_construction(self):
        for bad in (-1, 1.0, 1.5, "2", True, False):
            with self.subTest(bad=bad), self.assertRaises(QuantForgeError) as caught:
                Sample({"features": [1, 2, 3], "residual": [0, 0]}, weight=bad)
            self.assertEqual(caught.exception.code, "weight")

    def test_none_weight_is_the_ordinary_row(self):
        sample = Sample({"features": [1, 2, 3], "residual": [0, 0]}, weight=None)
        self.assertIsNone(sample.weight)

    def test_bad_weight_line_rejected_by_scan(self):
        raw = (b'{"id":"ok","inputs":{"features":[1,0,0],"residual":[0,0]},"weight":2}\n'
               b'{"id":"bad","inputs":{"features":[1,0,0],"residual":[0,0]},"weight":-1}\n')
        graph = load_graph(GRAPH)
        scan = scan_feed(graph, BytesIO(raw), "source")
        self.assertEqual((scan.accepted, scan.rejected), (1, 1))
        self.assertEqual(scan.issues[0].code, "weight")
        self.assertEqual(scan.issues[0].line, 2)


class WeightedCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = load_graph(GRAPH)
        cls.samples = tuple(read_samples(WEIGHTED))

    def test_fixture_weights_parse(self):
        self.assertEqual([s.weight for s in self.samples], [1, 3, 0])

    def test_weighted_quantile_ranges_and_evidence(self):
        session = CalibrationSession(self.graph, quantile=0.9)
        session.observe_all(self.samples)
        state = session.freeze()
        self.assertEqual(state.samples, 3)
        self.assertIsNotNone(state.weighting)
        self.assertEqual((state.weighting.quantile, state.weighting.total_weight,
                          state.weighting.rows), (0.9, 4, 3))
        # Hand-computed weighted quantiles (see WeightedQuantileTests).
        self.assertEqual(state.signals["features"].low, -2.0)
        self.assertEqual(state.signals["features"].high, 2.0)
        self.assertEqual(state.signals["features"].quantile, 0.9)
        self.assertEqual(state.signals["left"].high, 20.25)
        self.assertEqual(state.signals["left"].quantile, 0.9)
        # The zero-weight extreme row (features [-4, 4, 0]) does not move the
        # q=0.9 bound; q=1 would reach the weight-1 extreme of 10.
        auto_session = CalibrationSession(self.graph)
        auto_session.observe_all(self.samples)
        auto = auto_session.freeze()
        self.assertEqual(auto.weighting.quantile, 1.0)
        self.assertEqual(auto.signals["features"].high, 10.0)

    def test_zero_weight_rows_are_inert_but_accepted(self):
        rows = [
            Sample({"features": [100, 100, 100], "residual": [0, 0]}, weight=0),
            Sample({"features": [1, 1, 1], "residual": [0, 0]}, weight=1),
        ]
        session = CalibrationSession(self.graph, quantile=0.5)
        session.observe_all(rows)
        state = session.freeze()
        self.assertEqual(state.samples, 2)
        self.assertEqual(state.weighting.total_weight, 1)
        self.assertEqual(state.signals["features"].high, 1.0)

    def test_all_zero_weights_cannot_compile(self):
        rows = [
            Sample({"features": [1, 2, 3], "residual": [0, 0]}, weight=0),
            Sample({"features": [3, 2, 1], "residual": [1, 1]}, weight=0),
        ]
        session = CalibrationSession(self.graph, quantile=0.9)
        session.observe_all(rows)
        state = session.freeze()
        self.assertEqual(state.weighting.total_weight, 0)
        self.assertTrue(all(item.empty for item in state.signals.values()))
        with self.assertRaisesRegex(QuantForgeError, "empty-weights"):
            compile_model(self.graph, state)

    def test_unweighted_calibration_payload_is_the_v1_shape(self):
        training = tuple(read_samples(FIXTURES / "calibration.jsonl"))
        session = CalibrationSession(self.graph)
        session.observe_all(training)
        state = session.freeze()
        document = state.to_dict()
        self.assertEqual(set(document),
                         {"graph_digest", "status", "samples", "prefix", "signals", "weights"})
        self.assertIsNone(state.weighting)
        model = compile_model(self.graph, state).model
        # The known v1 scale from the max-magnitude rule is unchanged.
        self.assertEqual(model.scales["features"], 2.0 / 127)

    def test_bad_weight_file_leaves_no_calibration(self):
        with TemporaryDirectory() as temp:
            bad = Path(temp, "bad.jsonl")
            bad.write_text(
                '{"id":"ok","inputs":{"features":[1,0,0],"residual":[0,0]},"weight":2}\n'
                '{"id":"bad","inputs":{"features":[1,0,0],"residual":[0,0]},"weight":-2}\n')
            out = Path(temp, "cal.qf")
            with self.assertRaises(QuantForgeError):
                calibrate_file(GRAPH, bad, out, quantile=0.9)
            self.assertFalse(out.exists())

    def test_weighted_checkpoint_resume_matches_direct_session(self):
        direct = CalibrationSession(self.graph, quantile=0.9)
        direct.observe_all(self.samples)
        expected = direct.freeze().digest
        with TemporaryDirectory() as temp:
            path = Path(temp, "state.qf")
            session = open_checkpoint(path, self.graph, quantile=0.9)
            session.observe(self.samples[0])
            recovered = open_checkpoint(path, self.graph, resume=True)
            recovered.observe_all(self.samples[1:])
            self.assertEqual(recovered.freeze().digest, expected)
            self.assertEqual(load_calibration(path, self.graph).digest, expected)


class WeightedCompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = load_graph(GRAPH)
        cls.samples = tuple(read_samples(WEIGHTED))
        cls.calibration = CalibrationSession(cls.graph, quantile=0.9)
        cls.calibration.observe_all(cls.samples)
        cls.calibration = cls.calibration.freeze()
        cls.model = compile_model(cls.graph, cls.calibration).model

    def test_weighted_mean_and_rms_are_hand_computed(self):
        report = compare(self.graph, self.model, self.samples, calibration=self.calibration)
        self.assertIsNotNone(report.weighting)
        self.assertEqual(report.weighting.total_weight, 4)
        self.assertEqual(report.weighting.quantile, 0.9)
        features = next(layer for layer in report.layers if layer.name == "features")
        # Scale 2/127 clips the weight-1 row value 10 to code 127 -> err 8;
        # row w=3 is exact; the w=0 row is inert. Weighted denominator 12.
        self.assertEqual(features.errors.values, 12)
        self.assertAlmostEqual(features.errors.maximum, 8.0)
        self.assertAlmostEqual(features.errors.mean, 8.0 / 12.0)
        self.assertAlmostEqual(features.errors.root_mean_square, (64.0 / 12.0) ** 0.5)
        # Saturation stays an unweighted execution count over all rows.
        self.assertEqual(features.saturation.values, 9)
        self.assertTrue(report.passed)

    def test_weighted_report_round_trips_through_contract(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "report.qf")
            report = compare(self.graph, self.model, self.samples, calibration=self.calibration)
            save_report(path, report)
            loaded = load_report(path, self.model)
            self.assertEqual(loaded.digest, report.digest)
            self.assertEqual(loaded.weighting, report.weighting)
            self.assertEqual(
                [layer.errors.to_dict() for layer in loaded.layers],
                [layer.errors.to_dict() for layer in report.layers])

    def test_weight_mismatch_is_rejected(self):
        first = self.samples[0]
        altered = (
            Sample(first.inputs, first.reference, first.location, 2),
            *self.samples[1:],
        )
        self.assertEqual([row.weight for row in altered], [2, 3, 0])
        with self.assertRaisesRegex(QuantForgeError, "weight-mismatch"):
            compare(self.graph, self.model, altered, calibration=self.calibration)

    def test_same_weights_via_workflow_files(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cal_path = root / "cal.qf"
            model_path = root / "model.qf"
            report_path = root / "report.qf"
            state = calibrate_file(GRAPH, WEIGHTED, cal_path, quantile=0.9)
            built = compile_file(GRAPH, cal_path, model_path)
            self.assertEqual(built.model.digest, compile_model(self.graph, state).model.digest)
            report = compare_file(GRAPH, model_path, WEIGHTED, report_path,
                                  calibration_path=cal_path)
            self.assertTrue(report.passed)
            self.assertIsNotNone(report.weighting)
            self.assertTrue(report_path.exists())
            # check-chain style reload of the calibration with graph.
            loaded = load_calibration(cal_path, self.graph)
            self.assertEqual(loaded.digest, state.digest)

    def test_unweighted_compare_has_no_weighting_section(self):
        evaluation = tuple(read_samples(FIXTURES / "evaluation.jsonl"))
        training = tuple(read_samples(FIXTURES / "calibration.jsonl"))
        session = CalibrationSession(self.graph)
        session.observe_all(training)
        cal = session.freeze()
        model = compile_model(self.graph, cal).model
        report = compare(self.graph, model, evaluation, calibration=cal)
        self.assertIsNone(report.weighting)
        self.assertNotIn("weighting", report.to_dict())


class WeightedCliTests(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run([sys.executable, "-m", "quantforge", *args],
                              capture_output=True, text=True, cwd=str(FIXTURES.parent), env=env)

    def test_cli_weighted_pipeline(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cal, model, report = root / "cal.qf", root / "model.qf", root / "report.qf"
            proc = self._run("calibrate", str(GRAPH), str(WEIGHTED), "-o", str(cal),
                             "--quantile", "0.9")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["weighting"]["total_weight"], 4)
            self.assertEqual(summary["weighting"]["quantile"], 0.9)
            self._run("compile", str(GRAPH), str(cal), "-o", str(model))
            proc = self._run("compare", str(GRAPH), str(model), str(WEIGHTED),
                             "--calibration", str(cal), "-o", str(report))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(report.read_text())["payload"]
            self.assertEqual(payload["weighting"]["total_weight"], 4)
            features = next(layer for layer in payload["layers"] if layer["id"] == "features")
            self.assertAlmostEqual(features["errors"]["mean_abs"], 8.0 / 12.0)

    def test_cli_bad_weight_exits_2_without_output(self):
        with TemporaryDirectory() as temp:
            bad = Path(temp, "bad.jsonl")
            bad.write_text('{"inputs":{"features":[1,0,0],"residual":[0,0]},"weight":-1}\n')
            out = Path(temp, "cal.qf")
            proc = self._run("calibrate", str(GRAPH), str(bad), "-o", str(out))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("weight", proc.stderr)
            self.assertFalse(out.exists())

    def test_cli_zero_weight_compile_blocked(self):
        with TemporaryDirectory() as temp:
            zero = Path(temp, "zero.jsonl")
            zero.write_text(
                '{"id":"z","inputs":{"features":[1,2,3],"residual":[0,0]},"weight":0}\n')
            cal, model = Path(temp, "cal.qf"), Path(temp, "model.qf")
            proc = self._run("calibrate", str(GRAPH), str(zero), "-o", str(cal), "--quantile", "0.9")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            proc = self._run("compile", str(GRAPH), str(cal), "-o", str(model))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("empty-weights", proc.stderr)


if __name__ == "__main__":
    unittest.main()
