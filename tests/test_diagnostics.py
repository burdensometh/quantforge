
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from quantforge.calibrate import CalibrationSession, Sample, read_samples
from quantforge.calibrate.diagnostics import review_ranges
from quantforge.calibrate.diff import diff_calibration
from quantforge.calibrate.scan import scan_feed
from quantforge.compare import compare
from quantforge.compare.compilation import audit_compilation
from quantforge.compare.measurement import measure_sample
from quantforge.compare.regression import assess_recalibration
from quantforge.compare.replay import replay
from quantforge.graph import QuantForgeError
from quantforge.graph.inspect import inspect_graph
from quantforge.kernel import Runner
from quantforge.kernel.bounds import preflight
from quantforge.kernel.witness import explain
from quantforge.portable import ExecutionRecord, load_graph, open_checkpoint
from quantforge.quant import IntModel, compile_model
from quantforge.quant.diff import diff_models


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = load_graph(FIXTURES / "branch.json")
        cls.training = tuple(read_samples(FIXTURES / "calibration.jsonl"))
        cls.evaluation = tuple(read_samples(FIXTURES / "evaluation.jsonl"))
        session = CalibrationSession(cls.graph)
        session.observe_all(cls.training)
        cls.stats = session.freeze()
        cls.model = compile_model(cls.graph, cls.stats).model
        alternate = CalibrationSession(cls.graph)
        alternate.observe_all(cls.evaluation)
        cls.other_stats = alternate.freeze()
        cls.other = compile_model(cls.graph, cls.other_stats).model

    def test_topology_selected_output(self):
        inspection = inspect_graph(self.graph, ("merge",)).to_dict()
        self.assertEqual(inspection["active_signal_count"], 6)
        self.assertEqual(inspection["inactive_signal_count"], 2)
        selected = {entry["id"]: entry for entry in inspection["signals"]}
        self.assertEqual(selected["left"]["physical_output_axis"], 1)
        self.assertEqual(selected["merge"]["depth"], 3)
        self.assertEqual(selected["joined"]["active_for"], [])

    def test_outside_coverage_with_witness(self):
        baseline = review_ranges(self.graph, self.stats, self.training)
        self.assertTrue(baseline.matched_prefix)
        self.assertFalse(any(item.outside for item in baseline.signals))
        review = review_ranges(self.graph, self.stats, self.evaluation, signals=("features",))
        self.assertFalse(review.matched_prefix)
        self.assertEqual(review.signals[0].below, 1)
        self.assertEqual(review.signals[0].above, 1)
        self.assertEqual(review.signals[0].first_above.channel, 0)
        self.assertEqual(review.signals[0].first_below.sample_ordinal, 4)

    def test_range_diff_generation(self):
        changes = diff_calibration(self.graph, self.stats, self.other_stats)
        self.assertFalse(changes.matched_prefix)
        features = next(item for item in changes.changed if item.name == "features")
        self.assertEqual(features.relation, "expanded")
        self.assertEqual(diff_calibration(self.graph, self.stats, self.stats).changed, ())

    def test_model_diff_locates_coefficients(self):
        raw = self.model.to_dict()
        raw["nodes"][0]["dense"]["weights"][1][1] += 1
        changed = IntModel.from_dict(raw)
        result = diff_models(self.model, changed)
        self.assertTrue(result.same_graph)
        self.assertFalse(result.same_payload)
        self.assertFalse(result.scales)
        item = result.nodes[0].dense.channels[0]
        self.assertEqual((item.channel, item.changed_codes, item.first_changed_code), (1, 1, 1))
        difference = diff_models(self.model, self.other)
        self.assertFalse(difference.same_calibration)
        self.assertTrue(difference.scales)

    def test_explanation_covers_branches_and_dense(self):
        witness = explain(self.model, self.evaluation[1].inputs, {"joined": (2,), "left": (1,)})
        joined, left = witness.selected
        self.assertEqual((joined.values[0].operands[0].name,
                          joined.values[0].operands[0].index), ("merge", 0))
        dense = left.values[0].dense
        self.assertEqual(dense.accumulator, dense.dot + dense.bias)
        self.assertEqual(dense.source_axis, 1)

    def test_preflight_singleton_matches_actual_integer_trace(self):
        codes = {"features": (-9, 14, 55), "residual": (11, 2)}
        constraints = {key: [[value, value] for value in row] for key, row in codes.items()}
        observed = Runner(self.model).run_codes(codes, trace=True)
        for entry in preflight(self.model, constraints).signals:
            self.assertEqual(observed.trace[entry.name], tuple(item.clipped.low for item in entry.bounds))
            self.assertTrue(all(item.clipped.high == item.clipped.low for item in entry.bounds))
        with self.assertRaisesRegex(QuantForgeError, "interval"):
            preflight(self.model, {"residual": [[0, 1000], [1, 1]]})

    def test_compilation_audit_detects_validly_encoded_model_drift(self):
        result = audit_compilation(self.graph, self.stats, self.model)
        self.assertTrue(result.matched)
        self.assertGreater(result.checked, 20)
        raw = self.model.to_dict()
        raw["nodes"][0]["dense"]["weights"][0][0] -= 1
        raw["scales"]["features"] *= 2
        bad = audit_compilation(self.graph, self.stats, IntModel.from_dict(raw), max_examples=1)
        self.assertEqual(bad.mismatches, 2)
        self.assertEqual(bad.examples[0].location, "scales.features")

    def test_scan_reports_real_line_ordinals_and_prefix(self):
        row = json.dumps({"id": "zero", "inputs": self.training[0].inputs}).encode()
        raw = b"\n" + row + b'\n{"features":[0,0,0]}\n[NaN]\n'
        scan = scan_feed(self.graph, BytesIO(raw), "source", max_issues=1)
        self.assertEqual((scan.lines, scan.blank, scan.accepted, scan.rejected), (4, 1, 1, 2))
        self.assertEqual(scan.issues[0].line, 3)
        session = CalibrationSession(self.graph)
        self.assertEqual(scan.prefix, session.observe(self.training[0]).prefix)

    def test_stale_checkpoint_cannot_replace_latest_generation(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "cal.qf"
            first = open_checkpoint(target, self.graph)
            stale = open_checkpoint(target, self.graph, resume=True)
            first.observe(self.training[0])
            with self.assertRaisesRegex(QuantForgeError, "checkpoint-changed"):
                stale.observe(self.training[1])
            self.assertEqual(stale.state.samples, 0)
            reopened = open_checkpoint(target, self.graph, resume=True)
            self.assertEqual(reopened.state.prefix, first.state.prefix)

    def test_replay_rechecks_reference_and_records_drift(self):
        rows = [sample.inputs for sample in self.evaluation]
        report = compare(self.graph, self.model, rows, calibration=self.stats)
        record = ExecutionRecord.from_batch(Runner(self.model).run_batch(rows))
        verified = replay(self.graph, self.model, report, self.evaluation, calibration=self.stats,
                          execution=record, verify_integer=True)
        self.assertTrue(verified.matched)
        self.assertEqual(verified.reference_checked, 32)
        changed = replay(self.graph, self.model, report, self.training, calibration=self.stats,
                         execution=record, max_differences=1)
        self.assertFalse(changed.matched)
        self.assertGreater(changed.differences, 1)
        self.assertEqual(len(changed.first), 1)

    def test_measurement_uses_both_references(self):
        measured = measure_sample(self.graph, self.model, self.evaluation[3].inputs, "features")
        self.assertEqual(measured.reference_saturation, measured.saturation)
        self.assertEqual(measured.channels[0].reference, 12.0)
        self.assertEqual(measured.channels[0].expected_integer, 127)

    def test_regression_tracks_per_value_direction(self):
        same = assess_recalibration(self.graph, self.model, self.model, self.evaluation)
        self.assertTrue(all(result.improved == result.worsened == 0 for result in same.signals))
        changed = assess_recalibration(self.graph, self.model, self.other, self.evaluation,
                                       signals=("features",))
        first = changed.signals[0]
        self.assertEqual(first.improved + first.worsened + first.equal, 12)
        self.assertGreater(first.improved, 0)
