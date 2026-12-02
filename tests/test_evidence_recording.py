
"""Optional per-signal rounding and saturation evidence contracts."""

from pathlib import Path
import json
import unittest
from tempfile import TemporaryDirectory

from quantforge.calibrate import CalibrationSession, read_samples
from quantforge.kernel import Runner
from quantforge.kernel.evidence import RoundingCounts, classify_rounding
from quantforge.portable import ExecutionRecord, load_execution, load_graph, save_execution, save_model
from quantforge.quant import IntModel, compile_model
from quantforge.quant.numeric import (
    ROUND_EXACT,
    ROUND_FRACTIONAL,
    ROUND_TIE_NEGATIVE,
    ROUND_TIE_POSITIVE,
)
from quantforge.workflow import execute_file


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _model() -> IntModel:
    # x scale 0.5, y identity at scale 1.0 -> y conversion ratio is 1/2.
    return IntModel.from_dict({
        "name": "evidence", "graph_digest": "1" * 64, "calibration_digest": "2" * 64,
        "scheme": "symmetric-int8", "rounding": "nearest-even",
        "inputs": [{"id": "x", "width": 8}], "outputs": ["y"],
        "scales": {"x": 0.5, "y": 1.0},
        "nodes": [{"id": "y", "op": "identity", "width": 8, "inputs": ["x"]}],
    })


class RoundingClassificationTests(unittest.TestCase):
    def test_exact_ties_and_other_fractions(self):
        self.assertEqual(classify_rounding(6, 2), ROUND_EXACT)
        self.assertEqual(classify_rounding(-6, 2), ROUND_EXACT)
        self.assertEqual(classify_rounding(5, 2), ROUND_TIE_POSITIVE)
        self.assertEqual(classify_rounding(-5, 2), ROUND_TIE_NEGATIVE)
        self.assertEqual(classify_rounding(1, 2), ROUND_TIE_POSITIVE)
        self.assertEqual(classify_rounding(-1, 2), ROUND_TIE_NEGATIVE)
        self.assertEqual(classify_rounding(1, 3), ROUND_FRACTIONAL)
        self.assertEqual(classify_rounding(-7, 4), ROUND_FRACTIONAL)
        # Boundary half values at the int8 endpoints.
        self.assertEqual(classify_rounding(255, 2), ROUND_TIE_POSITIVE)
        self.assertEqual(classify_rounding(-255, 2), ROUND_TIE_NEGATIVE)

    def test_ratios_share_actual_events_and_empty_denominator_is_null(self):
        counts = RoundingCounts(exact=1, tie_positive=1, tie_negative=1, fractional=1)
        self.assertEqual(counts.roundings, 4)
        self.assertEqual(counts.ratios(), {
            "exact": 0.25, "tie_positive": 0.25,
            "tie_negative": 0.25, "fractional": 0.25})
        empty = RoundingCounts()
        self.assertEqual(empty.roundings, 0)
        self.assertTrue(all(value is None for value in empty.ratios().values()))
        restored = RoundingCounts.from_dict(counts.to_dict(), "counts")
        self.assertEqual(restored, counts)


class EvidenceExecutionTests(unittest.TestCase):
    def setUp(self):
        self.model = _model()
        # Exact pre-round ratios for x/0.5 = 2*v cover all four classes.
        self.row = [0.0, 0.25, -0.25, 0.125, 0.75, -0.75, 0.625, 1.0]

    def test_float_run_classifies_exact_values(self):
        result = Runner(self.model).run(self.row, trace=True, evidence=True)
        x = result.rounding["x"]
        self.assertEqual((x.exact, x.tie_positive, x.tie_negative, x.fractional),
                         (2, 2, 2, 2))
        self.assertEqual(x.roundings, 8)
        self.assertEqual(x.ratios()["tie_positive"], 0.25)
        self.assertEqual(result.trace["x"], (0, 0, 0, 0, 2, -2, 1, 2))
        # y rounds the x codes through ratio 1/2; independently derived classes.
        y = result.rounding["y"]
        expected = {"exact": 0, "tie_positive": 0, "tie_negative": 0, "fractional": 0}
        for code in result.trace["x"]:
            expected[classify_rounding(code, 2)] += 1
        self.assertEqual((y.exact, y.tie_positive, y.tie_negative, y.fractional),
                         (expected[ROUND_EXACT], expected[ROUND_TIE_POSITIVE],
                          expected[ROUND_TIE_NEGATIVE], expected[ROUND_FRACTIONAL]))
        self.assertEqual(result.codes["y"], (0, 0, 0, 0, 1, -1, 0, 1))

    def test_endpoint_is_not_saturation_but_boundary_tie_is(self):
        endpoint_model = IntModel.from_dict({
            "name": "endpoint", "graph_digest": "3" * 64, "calibration_digest": "4" * 64,
            "scheme": "symmetric-int8", "rounding": "nearest-even",
            "inputs": [{"id": "x", "width": 4}], "outputs": ["x"],
            "scales": {"x": 0.5}, "nodes": [],
        })
        endpoint = Runner(endpoint_model).run([63.5, 64.0, 63.0, -63.5], evidence=True)
        self.assertEqual(endpoint.codes["x"], (127, 127, 126, -127))
        self.assertEqual(endpoint.saturation["x"].below, 0)
        self.assertEqual(endpoint.saturation["x"].above, 1)  # 64/0.5 == 128

        tie_model = IntModel.from_dict({
            "name": "boundary-tie", "graph_digest": "5" * 64, "calibration_digest": "6" * 64,
            "scheme": "symmetric-int8", "rounding": "nearest-even",
            "inputs": [{"id": "x", "width": 2}], "outputs": ["x"],
            "scales": {"x": 1.0}, "nodes": [],
        })
        ties = Runner(tie_model).run([127.5, -127.5], evidence=True)
        self.assertEqual((ties.rounding["x"].tie_positive,
                          ties.rounding["x"].tie_negative), (1, 1))
        self.assertEqual(ties.saturation["x"].above, 1)
        self.assertEqual(ties.saturation["x"].below, 1)

    def test_preencoded_inputs_do_not_round(self):
        codes = [1, -1, 2, -2, 127, -127, 0, 64]
        result = Runner(self.model).run_codes({"x": codes}, evidence=True)
        x = result.rounding["x"]
        self.assertEqual(x.roundings, 0)
        self.assertTrue(all(value is None for value in x.ratios().values()))
        y = result.rounding["y"]
        self.assertEqual(y.roundings, 8)
        self.assertEqual(result.codes["y"], (0, 0, 1, -1, 64, -64, 0, 32))

    def test_empty_batch_has_null_ratios(self):
        batch = Runner(self.model).run_batch((), evidence=True)
        self.assertIsNotNone(batch.rounding)
        for counts in batch.rounding.values():
            self.assertEqual(counts.roundings, 0)
            self.assertTrue(all(value is None for value in counts.ratios().values()))

    def test_evidence_round_trip_and_old_record_annotation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "execution.qf"
            batch = Runner(self.model).run_batch([self.row], evidence=True)
            record = ExecutionRecord.from_batch(batch)
            save_execution(path, record)

            envelope = json.loads(path.read_bytes())
            self.assertEqual(envelope["kind"], "quantforge.execution")
            self.assertIn("rounding", envelope["payload"])

            reopened = load_execution(path, self.model)
            self.assertEqual(reopened.digest, record.digest)
            self.assertEqual(reopened.missing_sections, ())
            self.assertEqual(reopened.rounding.to_dict(), record.rounding.to_dict())
            self.assertEqual(reopened.rows[0].codes["y"], (0, 0, 0, 0, 1, -1, 0, 1))

            # A default run writes the original v1 payload without the section.
            plain_path = root / "plain.qf"
            plain = ExecutionRecord.from_batch(Runner(self.model).run_batch([self.row]))
            save_execution(plain_path, plain)
            raw = json.loads(plain_path.read_bytes())
            self.assertNotIn("rounding", raw["payload"])
            old = load_execution(plain_path, self.model)
            self.assertIsNone(old.rounding)
            self.assertEqual(old.missing_sections, ("rounding",))

    def test_execute_file_evidence_flag_on_fixture(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / "model.qf"
            graph = load_graph(FIXTURES / "branch.json")
            session = CalibrationSession(graph)
            session.observe_all(read_samples(FIXTURES / "calibration.jsonl"))
            compiled = compile_model(graph, session.freeze()).model
            save_model(model_path, compiled)
            output = root / "run.qf"
            record = execute_file(model_path, FIXTURES / "evaluation.jsonl", output,
                                  evidence=True)
            self.assertIsNotNone(record.rounding)
            self.assertEqual(set(record.rounding), set(compiled.widths))
            loaded = load_execution(output, compiled)
            self.assertEqual(loaded.rounding.to_dict(), record.rounding.to_dict())


if __name__ == "__main__":
    unittest.main()
