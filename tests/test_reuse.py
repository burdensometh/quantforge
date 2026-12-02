import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from quantforge.graph import QuantForgeError
from quantforge.kernel import Runner
from quantforge.portable import load_model
from quantforge.workflow import calibrate_file, compile_file, execute_file


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
GRAPH = FIXTURES / "branch.json"
TRAIN = FIXTURES / "calibration.jsonl"
EVAL = FIXTURES / "evaluation.jsonl"

# Same features rows as the training feed, wider residual excursions.
RESIDUAL_SHIFT = [
    {"id": "zero", "inputs": {"features": [0, 0, 0], "residual": [0, 0]}},
    {"id": "mixed", "inputs": {"features": [1, -2, 0.5], "residual": [0.5, -2]}},
    {"id": "negative", "inputs": {"features": [-2, -1, -0.75], "residual": [-4, 2]}},
    {"id": "positive", "inputs": {"features": [2, 1, 1], "residual": [4, 4]}},
]

# Same residual rows as the training feed, one wider features excursion.
FEATURES_SHIFT = [
    {"id": "zero", "inputs": {"features": [0, 0, 0], "residual": [0, 0]}},
    {"id": "mixed", "inputs": {"features": [1, -2, 0.5], "residual": [0.25, -1]}},
    {"id": "negative", "inputs": {"features": [-2, -1, -0.75], "residual": [-2, 1]}},
    {"id": "positive", "inputs": {"features": [3, 1, 1], "residual": [2, 2]}},
]

RESIDUAL_SHIFT_AGAIN = [
    {"id": "zero", "inputs": {"features": [0, 0, 0], "residual": [0, 0]}},
    {"id": "mixed", "inputs": {"features": [1, -2, 0.5], "residual": [0.75, -3]}},
    {"id": "negative", "inputs": {"features": [-2, -1, -0.75], "residual": [-6, 3]}},
    {"id": "positive", "inputs": {"features": [2, 1, 1], "residual": [6, 6]}},
]


class ReuseTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cal = self.root / "cal.qf"
        self.model = self.root / "model.qf"
        calibrate_file(GRAPH, TRAIN, self.cal)
        self.built = compile_file(GRAPH, self.cal, self.model)

    def _calibrate_rows(self, rows, name):
        feed = self.root / f"{name}.jsonl"
        feed.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        target = self.root / f"{name}.qf"
        calibrate_file(GRAPH, feed, target)
        return target

    def _compile_pair(self, calibration, stem, reuse):
        reused = compile_file(GRAPH, calibration, self.root / f"{stem}.qf", reuse=reuse)
        full = compile_file(GRAPH, calibration, self.root / f"{stem}-full.qf")
        return reused, full

    def test_single_branch_change_reuses_unaffected_dense(self):
        shifted = self._calibrate_rows(RESIDUAL_SHIFT, "residual-shift")
        reused, full = self._compile_pair(shifted, "model-r", self.model)
        self.assertEqual(reused.facts.coefficients, 10)
        self.assertEqual(reused.facts.reused_nodes, ("left",))
        self.assertEqual(reused.facts.reused_coefficients, 6)
        self.assertEqual(reused.facts.rebuilt_nodes, ("right",))
        self.assertEqual(reused.facts.rebuilt_coefficients, 4)
        self.assertLess(reused.facts.rebuilt_coefficients, full.facts.coefficients)
        self.assertEqual(full.facts.rebuilt_coefficients, 10)
        self.assertEqual(reused.model.digest, full.model.digest)
        self.assertEqual((self.root / "model-r.qf").read_bytes(),
                         (self.root / "model-r-full.qf").read_bytes())

    def test_reused_model_matches_full_compile_layer_by_layer(self):
        shifted = self._calibrate_rows(RESIDUAL_SHIFT, "residual-shift")
        reused, full = self._compile_pair(shifted, "model-r", self.model)
        reused_runner = Runner(reused.model)
        full_runner = Runner(full.model)
        rows = [
            {"features": [1, -2, 0.5], "residual": [0.25, -1]},
            {"features": [12, -8, 0.5], "residual": [-9, 8]},
        ]
        for row in rows:
            with self.subTest(row=row):
                actual = reused_runner.run(row, trace=True)
                expected = full_runner.run(row, trace=True)
                self.assertEqual(actual.trace, expected.trace)
                self.assertEqual(actual.codes, expected.codes)
                self.assertEqual(actual.saturation, expected.saturation)
        reused_run = execute_file(self.root / "model-r.qf", EVAL, self.root / "run-r.qf")
        full_run = execute_file(self.root / "model-r-full.qf", EVAL, self.root / "run-f.qf")
        self.assertEqual(reused_run.digest, full_run.digest)
        self.assertEqual(reused_run.saturation, full_run.saturation)
        self.assertGreater(reused_run.saturation["features"].above, 0)

    def test_upstream_scale_change_rebuilds_consumers(self):
        shifted = self._calibrate_rows(FEATURES_SHIFT, "features-shift")
        reused, full = self._compile_pair(shifted, "model-f", self.model)
        self.assertEqual(reused.facts.rebuilt_nodes, ("left",))
        self.assertEqual(reused.facts.rebuilt_coefficients, 6)
        self.assertEqual(reused.facts.reused_nodes, ("right",))
        self.assertEqual(reused.facts.reused_coefficients, 4)
        self.assertEqual(reused.model.digest, full.model.digest)

    def test_unchanged_contract_reuses_every_dense_node(self):
        again = compile_file(GRAPH, self.cal, self.root / "again.qf", reuse=self.model)
        self.assertEqual(again.facts.reused_nodes, ("left", "right"))
        self.assertEqual(again.facts.reused_coefficients, 10)
        self.assertEqual(again.facts.rebuilt_coefficients, 0)
        self.assertEqual(again.model.digest, self.built.model.digest)

    def test_reuse_chains_across_compilation_generations(self):
        shifted = self._calibrate_rows(RESIDUAL_SHIFT, "residual-shift")
        middle = compile_file(GRAPH, shifted, self.root / "middle.qf", reuse=self.model)
        self.assertEqual(middle.facts.reused_coefficients, 6)
        shifted_again = self._calibrate_rows(RESIDUAL_SHIFT_AGAIN, "residual-shift-again")
        chained, full = self._compile_pair(shifted_again, "model-c", self.root / "middle.qf")
        self.assertEqual(chained.facts.reused_nodes, ("left",))
        self.assertEqual(chained.facts.rebuilt_nodes, ("right",))
        self.assertEqual(chained.facts.rebuilt_coefficients, 4)
        self.assertEqual(chained.model.digest, full.model.digest)

    def test_multiple_donors_first_matching_contract_wins(self):
        shifted = self._calibrate_rows(RESIDUAL_SHIFT, "residual-shift")
        middle = compile_file(GRAPH, shifted, self.root / "middle.qf", reuse=self.model)
        shifted_again = self._calibrate_rows(RESIDUAL_SHIFT_AGAIN, "residual-shift-again")
        donors = (self.root / "middle.qf", self.model)
        chained, full = self._compile_pair(shifted_again, "model-c", donors)
        self.assertEqual(chained.facts.reused_coefficients, 6)
        self.assertEqual(chained.model.digest, full.model.digest)

    def test_reuse_survives_process_restart(self):
        shifted = self._calibrate_rows(RESIDUAL_SHIFT, "residual-shift")
        full = compile_file(GRAPH, shifted, self.root / "full.qf")
        output = self.root / "reopened.qf"
        process = subprocess.run(
            [sys.executable, "-m", "quantforge", "compile", str(GRAPH), str(shifted),
             "-o", str(output), "--reuse", str(self.model)],
            capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(process.stdout)
        self.assertEqual(report["digest"], full.model.digest)
        self.assertEqual(report["work"]["reused_coefficients"], 6)
        self.assertEqual(report["work"]["reused_nodes"], ["left"])
        self.assertEqual(report["work"]["rebuilt_coefficients"], 4)
        self.assertEqual(report["work"]["rebuilt_nodes"], ["right"])
        self.assertLess(report["work"]["rebuilt_coefficients"], report["work"]["coefficients"])
        self.assertEqual(load_model(output).digest, full.model.digest)

    def test_donor_from_another_graph_is_rejected(self):
        other_graph = self.root / "other.json"
        document = json.loads(GRAPH.read_text())
        document["nodes"][0]["weights"]["rows"][0][0] = 1.5
        other_graph.write_text(json.dumps(document), encoding="utf-8")
        other_cal = self.root / "other-cal.qf"
        other_model = self.root / "other-model.qf"
        calibrate_file(other_graph, TRAIN, other_cal)
        compile_file(other_graph, other_cal, other_model)
        shifted = self._calibrate_rows(RESIDUAL_SHIFT, "residual-shift")
        with self.assertRaisesRegex(QuantForgeError, "reuse-identity"):
            compile_file(GRAPH, shifted, self.root / "out.qf", reuse=other_model)
        process = subprocess.run(
            [sys.executable, "-m", "quantforge", "compile", str(GRAPH), str(shifted),
             "-o", str(self.root / "out.qf"), "--reuse", str(other_model)],
            capture_output=True, text=True)
        self.assertEqual(process.returncode, 2)
        self.assertIn("reuse-identity", process.stderr)

    def test_output_cannot_alias_donor(self):
        with self.assertRaisesRegex(QuantForgeError, "would replace"):
            compile_file(GRAPH, self.cal, self.model, reuse=self.model)


if __name__ == "__main__":
    unittest.main()
