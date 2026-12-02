
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from quantforge.compare import load_report
from quantforge.calibrate import read_samples
from quantforge.graph import Graph, QuantForgeError
from quantforge.graph.contracts import content_digest
from quantforge.portable import load_calibration, load_execution, load_graph, load_model, save_model
from quantforge.portable import open_checkpoint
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

    def _reordered_graph(self) -> Graph:
        document = load_graph(GRAPH).to_dict()
        document["inputs"] = list(reversed(document["inputs"]))
        return Graph.from_dict(document)

    def test_checkpoint_resume_with_reordered_ports_keeps_identity(self):
        checkpoint = self.root / "open.qf"
        rows = list(read_samples(TRAIN))
        session = open_checkpoint(checkpoint, load_graph(GRAPH))
        session.observe(rows[0])
        resumed = open_checkpoint(checkpoint, self._reordered_graph(), resume=True)
        self.assertEqual(resumed.graph.digest, load_graph(GRAPH).digest)
        resumed.observe_all(rows[1:])
        frozen = resumed.freeze()
        self.assertEqual(frozen.graph_digest, load_graph(GRAPH).digest)
        direct = calibrate_file(GRAPH, TRAIN, self.root / "direct.qf")
        self.assertEqual(frozen.digest, direct.digest)

    def test_compare_accepts_reordered_source(self):
        path = self.root / "reordered.json"
        write_document(path, self._reordered_graph().to_dict())
        report = compare_file(path, self.model, EVAL, None, calibration_path=self.cal)
        self.assertTrue(report.passed)
        self.assertEqual(report.graph_digest, self.built.graph_digest)

    def test_compare_rejects_renamed_port(self):
        document = load_graph(GRAPH).to_dict()
        document["inputs"][0]["id"] = "feature_rows"
        for node in document["nodes"]:
            node["inputs"] = ["feature_rows" if ref == "features" else ref
                              for ref in node["inputs"]]
        path = self.root / "renamed.json"
        write_document(path, Graph.from_dict(document).to_dict())
        with self.assertRaisesRegex(QuantForgeError, "graph-identity"):
            compare_file(path, self.model, EVAL, None)
