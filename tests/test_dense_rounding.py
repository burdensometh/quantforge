
"""Optional Dense single-rounding calibration regime and its persistence."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from quantforge.calibrate import Calibration, CalibrationSession, Sample, read_samples
from quantforge.calibrate.diagnostics import review_ranges
from quantforge.graph import QuantForgeError
from quantforge.graph.execute import DENSE_SINGLE_ROUND, DENSE_V1, evaluate
from quantforge.graph.model import Graph
from quantforge.portable import load_calibration, load_graph, open_checkpoint
from quantforge.workflow import calibrate_file

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
GRAPH = FIXTURES / "branch.json"
TRAIN = FIXTURES / "calibration.jsonl"

# Calibration digest produced by the frozen v1 baseline (no regime field on disk).
V1_BASELINE_DIGEST = "0404009b4fb9c4898fa8341ed05efa98b18dc77d512e17e506cb46c57c6e772a"

CANCELLATION = {
    "version": 1,
    "name": "cancellation",
    "inputs": [{"id": "x", "width": 2}],
    "nodes": [
        {"id": "d", "op": "dense", "inputs": ["x"],
         "weights": {"layout": "out-in", "rows": [[10.0, -10.0]]}, "bias": [1.0]},
    ],
    "outputs": ["d"],
}

BLOWUP = {
    "version": 1,
    "name": "blowup",
    "inputs": [{"id": "x", "width": 2}],
    "nodes": [
        {"id": "d", "op": "dense", "inputs": ["x"],
         "weights": {"layout": "out-in", "rows": [[10.0, 10.0]]}, "bias": [0.0]},
    ],
    "outputs": ["d"],
}


class DenseRoundingTests(unittest.TestCase):
    def setUp(self):
        self.graph = load_graph(GRAPH)
        self.samples = tuple(read_samples(TRAIN))

    def test_default_v1_payload_and_digest_are_unchanged(self):
        state = CalibrationSession(self.graph)
        self.assertEqual(state.state.dense_rounding, DENSE_V1)
        state.observe_all(self.samples)
        frozen = state.freeze()
        self.assertNotIn("dense_rounding", frozen.to_dict())
        self.assertEqual(frozen.digest, V1_BASELINE_DIGEST)

    def test_single_round_matches_independent_scalar_reference(self):
        session = CalibrationSession(self.graph, dense_rounding=DENSE_SINGLE_ROUND)
        session.observe_all(self.samples)
        state = session.freeze()
        self.assertEqual(state.dense_rounding, DENSE_SINGLE_ROUND)
        self.assertEqual(state.to_dict()["dense_rounding"], DENSE_SINGLE_ROUND)
        from quantforge.compare.reference import float_reference
        for sample in self.samples:
            observed = evaluate(self.graph, sample.inputs,
                                dense_rounding=DENSE_SINGLE_ROUND).signals
            for name in self.graph.signal_names:
                self.assertEqual(observed[name], float_reference(self.graph, sample.inputs)[name])

    def test_overflowing_products_are_accepted_when_exact_sum_is_finite(self):
        graph = Graph.from_dict(CANCELLATION)
        sample = Sample({"x": [1e308, 1e308]})
        with self.assertRaisesRegex(QuantForgeError, "float-overflow"):
            evaluate(graph, sample.inputs, dense_rounding=DENSE_V1)
        run = evaluate(graph, sample.inputs, dense_rounding=DENSE_SINGLE_ROUND)
        self.assertEqual(run.signals["d"], (1.0,))
        session = CalibrationSession(graph, dense_rounding=DENSE_SINGLE_ROUND)
        accepted = session.observe(sample)
        self.assertEqual(accepted.samples, 1)
        self.assertEqual(accepted.signals["d"].high, 1.0)

    def test_unrepresentable_final_sum_fails_the_row_without_touching_statistics(self):
        graph = Graph.from_dict(BLOWUP)
        session = CalibrationSession(graph, dense_rounding=DENSE_SINGLE_ROUND)
        before = session.state
        with self.assertRaisesRegex(QuantForgeError, "float-overflow"):
            session.observe(Sample({"x": [1e308, 1e308]}))
        self.assertIs(session.state, before)
        self.assertEqual(session.state.samples, 0)
        self.assertTrue(all(entry.empty for entry in session.state.signals.values()))

    def test_regime_round_trips_through_the_calibration_file(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "cal.qf")
            saved = calibrate_file(GRAPH, TRAIN, path, dense_rounding=DENSE_SINGLE_ROUND)
            reloaded = load_calibration(path, self.graph)
            self.assertEqual(reloaded.dense_rounding, DENSE_SINGLE_ROUND)
            self.assertEqual(reloaded.digest, saved.digest)
            v1_path = Path(temp, "v1.qf")
            v1_state = calibrate_file(GRAPH, TRAIN, v1_path)
            self.assertNotIn("dense_rounding", load_calibration(v1_path).to_dict())
            self.assertNotEqual(reloaded.digest, v1_state.digest)

    def test_checkpoint_reopens_keep_the_same_regime(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "cal.qf")
            session = open_checkpoint(path, self.graph, dense_rounding=DENSE_SINGLE_ROUND)
            session.observe(self.samples[0])
            reopened = open_checkpoint(path, self.graph, resume=True)
            self.assertEqual(reopened.state.dense_rounding, DENSE_SINGLE_ROUND)
            reopened.observe_all(self.samples[1:])
            frozen = reopened.freeze()
            direct = CalibrationSession(self.graph, dense_rounding=DENSE_SINGLE_ROUND)
            direct.observe_all(self.samples)
            self.assertEqual(frozen.digest, direct.freeze().digest)

    def test_conflicting_regime_is_rejected_on_resume_and_session_reopen(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "cal.qf")
            open_checkpoint(path, self.graph, dense_rounding=DENSE_SINGLE_ROUND)
            with self.assertRaisesRegex(QuantForgeError, "dense-rounding"):
                open_checkpoint(path, self.graph, resume=True, dense_rounding=DENSE_V1)
        stored = CalibrationSession(self.graph, dense_rounding=DENSE_SINGLE_ROUND).state
        with self.assertRaisesRegex(QuantForgeError, "dense-rounding"):
            CalibrationSession(self.graph, stored, dense_rounding=DENSE_V1)

    def test_invalid_regime_is_rejected(self):
        with self.assertRaisesRegex(QuantForgeError, "unsupported"):
            CalibrationSession(self.graph, dense_rounding="twice")
        with self.assertRaisesRegex(QuantForgeError, "unsupported"):
            calibrate_file(GRAPH, TRAIN, Path("unused.qf"), dense_rounding="twice")

    def test_persisted_unknown_regime_is_rejected_on_load(self):
        session = CalibrationSession(self.graph, dense_rounding=DENSE_SINGLE_ROUND)
        payload = session.state.to_dict()
        payload["dense_rounding"] = "twice"
        with self.assertRaisesRegex(QuantForgeError, "unsupported"):
            Calibration.from_dict(payload)

    def test_empty_single_round_calibration_persists_the_regime(self):
        state = CalibrationSession(self.graph,
                                   dense_rounding=DENSE_SINGLE_ROUND).freeze()
        self.assertEqual(state.samples, 0)
        self.assertEqual(state.dense_rounding, DENSE_SINGLE_ROUND)
        reloaded = Calibration.from_dict(state.to_dict())
        self.assertEqual(reloaded.dense_rounding, DENSE_SINGLE_ROUND)
        self.assertEqual(reloaded.digest, state.digest)

    def test_range_review_uses_the_persisted_regime(self):
        session = CalibrationSession(self.graph, dense_rounding=DENSE_SINGLE_ROUND)
        session.observe_all(self.samples)
        calibration = session.freeze()
        review = review_ranges(self.graph, calibration, iter(self.samples))
        self.assertTrue(review.matched_prefix)
        self.assertFalse(any(item.outside for item in review.signals))
        graph = Graph.from_dict(CANCELLATION)
        overflowing = [Sample({"x": [1e308, 1e308]})]
        exact_session = CalibrationSession(graph, dense_rounding=DENSE_SINGLE_ROUND)
        exact_session.observe_all(overflowing)
        exact_calibration = exact_session.freeze()
        review = review_ranges(graph, exact_calibration, iter(overflowing))
        self.assertTrue(review.matched_prefix)
        self.assertEqual(review.signals[1].evaluated.high, 1.0)


if __name__ == "__main__":
    unittest.main()
