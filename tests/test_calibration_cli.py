
"""End-to-end CLI tests for calibration migration and provenance reuse."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from quantforge.calibrate import CalibrationSession, read_samples
from quantforge.graph import Graph
from quantforge.graph.contracts import content_digest
from quantforge.portable.io import atomic_bytes, json_bytes
from quantforge.portable import save_calibration


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
GRAPH = FIXTURES / "branch.json"
TRAIN = FIXTURES / "calibration.jsonl"


def write_v1_cache(path: Path, graph: Graph, samples) -> None:
    session = CalibrationSession(graph)
    session.observe_all(samples)
    state = session.freeze()
    payload = {
        "graph_digest": state.graph_digest,
        "status": state.status,
        "samples": state.samples,
        "prefix": state.prefix,
        "signals": {name: entry.range.to_dict() for name, entry in state.entries.items()},
        "weights": {
            name: {"axis": entry.axis,
                   "channels": [channel.to_dict() for channel in entry.channels]}
            for name, entry in state.weights.items()
        },
    }
    document = {"version": 1, "kind": "quantforge.calibration",
                "digest": content_digest(payload), "payload": payload}
    atomic_bytes(path, json_bytes(document) + b"\n")


class CalibrationCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.graph = Graph.from_dict(json.loads(GRAPH.read_text()))
        self.samples = tuple(read_samples(TRAIN))
        modified = self.graph.to_dict()
        modified["nodes"][1]["bias"] = [0.0, 0.5]
        self.modified_graph = self.root / "modified.json"
        self.modified_graph.write_text(json.dumps(modified))
        self.changed = Graph.from_dict(modified)

    def _run(self, *arguments) -> dict:
        environment = dict(os.environ)
        source = Path(__file__).resolve().parents[1] / "src"
        environment["PYTHONPATH"] = (
            str(source) if not environment.get("PYTHONPATH")
            else str(source) + os.pathsep + environment["PYTHONPATH"])
        process = subprocess.run(
            [sys.executable, "-m", "quantforge", *map(str, arguments)],
            capture_output=True, text=True, check=False, env=environment)
        self.assertEqual(process.returncode, 0, process.stderr)
        return json.loads(process.stdout)

    def test_migrate_then_reuse_and_compile_chain(self):
        v1 = self.root / "v1.qf"
        v2 = self.root / "v2.qf"
        reused = self.root / "reused.qf"
        model = self.root / "model.qf"
        write_v1_cache(v1, self.graph, self.samples)

        migration = self._run("migrate-calibration", GRAPH, v1, "-o", v2)
        self.assertEqual(migration["source_version"], 1)
        self.assertEqual(json.loads(v2.read_bytes())["version"], 2)
        # The v1 source stays byte-identical and remains readable.
        self.assertEqual(json.loads(v1.read_bytes())["version"], 1)

        result = self._run("calibrate", self.modified_graph, TRAIN,
                           "--reuse", v2, "-o", reused)
        plan = result["reuse"]
        self.assertFalse(plan["same_graph"])
        self.assertEqual(plan["stale_signals"], ["right", "merge", "joined", "final"])
        self.assertEqual(plan["reusable_signals"],
                         ["features", "residual", "left", "positive"])
        self._run("compile", self.modified_graph, reused, "-o", model)

        # A from-scratch calibration on the changed graph compiles identically.
        fresh = self.root / "fresh.qf"
        fresh_model = self.root / "fresh-model.qf"
        self._run("calibrate", self.modified_graph, TRAIN, "-o", fresh)
        self._run("compile", self.modified_graph, fresh, "-o", fresh_model)
        self.assertEqual(json.loads(fresh_model.read_text())["digest"],
                         json.loads(model.read_text())["digest"])

    def test_cross_graph_v1_reuse_is_rejected_at_cli(self):
        v1 = self.root / "v1.qf"
        write_v1_cache(v1, self.graph, self.samples)
        environment = dict(os.environ)
        source = Path(__file__).resolve().parents[1] / "src"
        environment["PYTHONPATH"] = (
            str(source) if not environment.get("PYTHONPATH")
            else str(source) + os.pathsep + environment["PYTHONPATH"])
        process = subprocess.run(
            [sys.executable, "-m", "quantforge", "calibrate", self.modified_graph,
             TRAIN, "--reuse", v1, "-o", self.root / "out.qf"],
            capture_output=True, text=True, check=False, env=environment)
        self.assertEqual(process.returncode, 2)
        self.assertIn("graph-identity", process.stderr)

    def test_native_v2_writer_round_trips_through_inspect(self):
        cache = self.root / "native.qf"
        session = CalibrationSession(self.graph)
        session.observe_all(self.samples)
        save_calibration(cache, session.freeze())
        envelope = json.loads(cache.read_bytes())
        self.assertEqual(envelope["version"], 2)
        inspection = self._run("inspect", "calibration", cache, "--graph", GRAPH)
        self.assertEqual(inspection["statistics"]["samples"], 4)


if __name__ == "__main__":
    unittest.main()
