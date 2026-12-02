from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from quantforge.calibrate import CalibrationSession, read_samples
from quantforge.calibrate.diagnostics import review_ranges
from quantforge.calibrate.scope import select_scope
from quantforge.calibrate.supplement import build_supplement
from quantforge.compare import compare, load_report
from quantforge.compare.compilation import audit_compilation
from quantforge.compare.replay import replay
from quantforge.graph import Graph, QuantForgeError
from quantforge.portable import (ExecutionRecord, load_calibration, load_graph, load_model,
                                 open_checkpoint, save_calibration, save_execution)
from quantforge.quant import compile_model
from quantforge.kernel import Runner
from quantforge.workflow import calibrate_file, check_chain, compile_file


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
GRAPH = FIXTURES / "branch.json"
TRAIN = FIXTURES / "calibration.jsonl"
EXTRA = FIXTURES / "evaluation.jsonl"


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.graph = load_graph(GRAPH)
        self.training = tuple(read_samples(TRAIN))

    def test_selecting_merge_extents_exclusive_branch_only(self):
        scope = select_scope(self.graph, ("merge",))
        self.assertEqual(scope.outputs, ("merge",))
        self.assertEqual(scope.extended, ("right", "positive", "merge"))
        self.assertEqual(scope.shared_inputs, ("features", "residual"))
        self.assertEqual(scope.shared_ancestors, ("left",))
        self.assertEqual(scope.unselected, ("joined", "final"))

    def test_selecting_terminal_output_extends_every_ancestor(self):
        scope = select_scope(self.graph, ("final",))
        self.assertEqual(scope.extended,
                         ("left", "right", "positive", "merge", "joined", "final"))
        self.assertEqual(scope.shared_ancestors, ())
        self.assertEqual(scope.unselected, ())

    def test_shared_signal_is_never_extended(self):
        # 'left' feeds both the selected 'positive' and the unselected 'joined'.
        scope = select_scope(self.graph, ("merge",))
        self.assertNotIn("left", scope.extended)
        self.assertIn("left", scope.shared_ancestors)

    def test_selection_must_name_declared_outputs(self):
        for outputs in ((), ("left",), ("merge", "merge")):
            with self.subTest(outputs=outputs), self.assertRaises(QuantForgeError):
                select_scope(self.graph, outputs)


class SupplementBuildTests(unittest.TestCase):
    def setUp(self):
        self.graph = load_graph(GRAPH)
        self.training = tuple(read_samples(TRAIN))
        self.extra = tuple(read_samples(EXTRA))
        session = CalibrationSession(self.graph)
        session.observe_all(self.training)
        self.base = session.freeze()

    def test_build_requires_frozen_and_single_generation(self):
        session = CalibrationSession(self.graph)
        with self.assertRaisesRegex(QuantForgeError, "unfinished"):
            build_supplement(self.graph, session.state, ("merge",))
        with self.assertRaisesRegex(QuantForgeError, "select at least one"):
            build_supplement(self.graph, self.base, ())

    def test_supplement_keeps_base_prefix_ranges_and_totals(self):
        state = build_supplement(self.graph, self.base, ("merge",))
        self.assertFalse(state.frozen)
        self.assertEqual(state.samples, self.base.samples)
        self.assertEqual(state.prefix, self.base.prefix)
        self.assertEqual(dict(state.signals), dict(self.base.signals))
        self.assertEqual(set(state.totals.values()), {self.base.samples})
        self.assertEqual(state.supplement.base, self.base.digest)

    def test_supplement_of_supplement_is_rejected(self):
        state = build_supplement(self.graph, self.base, ("merge",))
        frozen = CalibrationSession(self.graph, state).freeze()
        with self.assertRaisesRegex(QuantForgeError, "lineage"):
            build_supplement(self.graph, frozen, ("final",))


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.graph = load_graph(GRAPH)
        self.training = tuple(read_samples(TRAIN))
        self.extra = tuple(read_samples(EXTRA))
        session = CalibrationSession(self.graph)
        session.observe_all(self.training)
        self.base = session.freeze()
        self.reference = {}
        for name in self.graph.signal_names:
            self.reference[name] = self.base.signals[name]
        self.expected_totals = {name: self.base.samples for name in self.graph.signal_names}

    def _supplement(self):
        return CalibrationSession(self.graph,
                                  build_supplement(self.graph, self.base, ("merge",)))

    def test_only_extended_signals_accumulate_samples(self):
        session = self._supplement()
        scope = select_scope(self.graph, ("merge",))
        before = session.state
        mid = session.observe(self.extra[0])
        for name in self.graph.signal_names:
            if name in scope.extended:
                self.assertEqual(mid.totals[name], before.totals[name] + 1)
                self.assertEqual(mid.signals[name].count,
                                 before.signals[name].count + self.graph.widths[name])
            else:
                self.assertEqual(mid.totals[name], before.totals[name])
                self.assertEqual(mid.signals[name], before.signals[name])
        session.observe_all(self.extra[1:])
        state = session.freeze()
        self.assertEqual(state.samples, len(self.training) + len(self.extra))
        for name in self.graph.signal_names:
            self.assertEqual(state.totals[name],
                             len(self.training) + (len(self.extra) if name in scope.extended else 0))
            if name not in scope.extended:
                self.assertEqual(state.signals[name], self.base.signals[name])

    def test_new_prefix_extends_the_base_prefix(self):
        session = self._supplement()
        session.observe_all(self.extra)
        state = session.freeze()
        direct = CalibrationSession(self.graph)
        direct.observe_all(self.training + self.extra)
        self.assertEqual(state.prefix, direct.state.prefix)
        self.assertNotEqual(state.prefix, self.base.prefix)

    def test_shared_input_bounds_never_move(self):
        session = self._supplement()
        session.observe_all(self.extra)
        state = session.freeze()
        for name in ("features", "residual", "left", "joined", "final"):
            self.assertEqual(state.signals[name], self.base.signals[name])
        # The exclusive branch did see the wider evaluation values.
        self.assertEqual(state.signals["merge"].high, 18.875)

    def test_tampered_counts_are_rejected(self):
        session = self._supplement()
        session.observe_all(self.extra)
        state = session.freeze()
        from dataclasses import replace
        from types import MappingProxyType
        bad_rows = dict(state.rows)
        bad_rows["left"] = state.rows["left"] + 1
        bad = replace(state, rows=MappingProxyType(bad_rows))
        with self.assertRaisesRegex(QuantForgeError, "coverage"):
            bad.check_graph(self.graph)

    def test_review_ranges_replays_the_supplemented_feed(self):
        session = self._supplement()
        session.observe_all(self.extra)
        state = session.freeze()
        review = review_ranges(self.graph, state, self.training + self.extra,
                               signals=("merge", "left"))
        self.assertTrue(review.matched_prefix)
        merge = review.signals[0]
        self.assertEqual(merge.reference, state.signals["merge"])


class CompilationTests(unittest.TestCase):
    def setUp(self):
        self.graph = load_graph(GRAPH)
        self.training = tuple(read_samples(TRAIN))
        self.extra = tuple(read_samples(EXTRA))
        session = CalibrationSession(self.graph)
        session.observe_all(self.training)
        self.base = session.freeze()
        self.base_model = compile_model(self.graph, self.base).model
        extended = CalibrationSession(self.graph,
                                      build_supplement(self.graph, self.base, ("merge",)))
        extended.observe_all(self.extra)
        self.next = extended.freeze()
        self.next_model = compile_model(self.graph, self.next).model

    def test_compile_uses_each_signal_frozen_range(self):
        audit = audit_compilation(self.graph, self.next, self.next_model)
        self.assertTrue(audit.matched)
        for name in ("features", "residual", "left", "joined", "final"):
            self.assertEqual(self.next_model.scales[name], self.base_model.scales[name])
        # The exclusive branch was re-scaled by its widened observation.
        self.assertNotEqual(self.next_model.scales["merge"], self.base_model.scales["merge"])
        self.assertEqual(self.next_model.calibration_digest, self.next.digest)

    def test_frozen_shared_range_that_moved_would_be_rejected(self):
        # Every signal outside the exclusive scope keeps the base range, so
        # compiling the new generation must reuse the base model's scales and
        # coefficients for those signals.  The compile audit proves it.
        audit = audit_compilation(self.graph, self.next, self.next_model)
        self.assertTrue(audit.matched)
        for name in ("features", "residual", "left", "joined", "final"):
            self.assertEqual(self.next.signals[name], self.base.signals[name])
            self.assertEqual(self.next_model.scales[name], self.base_model.scales[name])
        # Substituting the base model would re-scale the extended branch twice.
        drift = audit_compilation(self.graph, self.next, self.base_model)
        self.assertFalse(drift.matched)
        self.assertNotEqual(drift.mismatches, 0)

    def test_both_generations_compile_and_run_independently(self):
        self.assertNotEqual(self.base_model.digest, self.next_model.digest)
        for stats, model in ((self.base, self.base_model), (self.next, self.next_model)):
            self.assertEqual(model.calibration_digest, stats.digest)
            report = compare(self.graph, model, (sample.inputs for sample in self.extra),
                             calibration=stats)
            self.assertGreaterEqual(report.samples, 1)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.graph = load_graph(GRAPH)
        self.training = tuple(read_samples(TRAIN))
        self.extra = tuple(read_samples(EXTRA))
        session = CalibrationSession(self.graph)
        session.observe_all(self.training)
        self.base = session.freeze()
        self.base_path = self.root / "base.qf"
        save_calibration(self.base_path, self.base)

    def _open(self, name: str, **kwargs):
        return open_checkpoint(self.root / name, self.graph, **kwargs)

    def test_interruption_keeps_generation_reopenable(self):
        armed = False

        def hook(stage, _target, _staged):
            if armed:
                raise InterruptedError(stage)

        session = open_checkpoint(self.root / "interrupted.qf", self.graph,
                                  base=self.base_path, outputs=("merge",), hook=hook)
        first = session.observe(self.extra[0])
        armed = True
        with self.assertRaises(InterruptedError):
            session.observe(self.extra[1])
        self.assertEqual(load_calibration(self.root / "interrupted.qf", self.graph).digest,
                         first.digest)
        reopened = open_checkpoint(self.root / "interrupted.qf", self.graph, resume=True,
                                   generation=self.base.digest)
        reopened.observe_all(self.extra[1:])
        self.assertEqual(reopened.freeze().samples, len(self.training) + len(self.extra))
        # The frozen base artifact was never touched.
        self.assertEqual(load_calibration(self.base_path, self.graph).digest, self.base.digest)

    def test_resume_refuses_a_different_base_generation(self):
        session = self._open("supp.qf", base=self.base_path, outputs=("merge",))
        session.observe(self.extra[0])
        with self.assertRaisesRegex(QuantForgeError, "lineage"):
            self._open("supp.qf", resume=True, generation="0" * 64)

    def test_resume_refuses_weight_mismatch(self):
        self._open("supp.qf", base=self.base_path, outputs=("merge",))
        changed = self.graph.to_dict()
        changed["nodes"][0]["weights"]["rows"][0][0] = 9.5
        with self.assertRaisesRegex(QuantForgeError, "weight-mismatch"):
            open_checkpoint(self.root / "supp.qf", Graph.from_dict(changed), resume=True)

    def test_resume_refuses_topology_mismatch(self):
        self._open("supp.qf", base=self.base_path, outputs=("merge",))
        changed = self.graph.to_dict()
        changed["nodes"] = [node for node in changed["nodes"] if node["id"] != "final"]
        changed["outputs"] = ["merge", "joined"]
        with self.assertRaisesRegex(QuantForgeError, "topology-mismatch"):
            open_checkpoint(self.root / "supp.qf", Graph.from_dict(changed), resume=True)

    def test_frozen_supplement_cannot_be_resumed(self):
        session = self._open("supp.qf", base=self.base_path, outputs=("merge",))
        session.observe_all(self.extra)
        session.freeze()
        with self.assertRaisesRegex(QuantForgeError, "frozen"):
            self._open("supp.qf", resume=True)

    def test_supplement_requires_a_new_file(self):
        other = self.root / "other-base.qf"
        save_calibration(other, self.base)
        self._open("supp.qf", base=other, outputs=("merge",))
        with self.assertRaisesRegex(QuantForgeError, "new file"):
            self._open("supp.qf", base=other, outputs=("merge",))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.graph = load_graph(GRAPH)
        self.training = tuple(read_samples(TRAIN))
        self.extra = tuple(read_samples(EXTRA))
        session = CalibrationSession(self.graph)
        session.observe_all(self.training)
        self.base = session.freeze()
        self.base_cal = self.root / "base.qf"
        self.base_model = self.root / "base-model.qf"
        save_calibration(self.base_cal, self.base)
        compile_file(GRAPH, self.base_cal, self.base_model)

        next_session = CalibrationSession(
            self.graph, build_supplement(self.graph, self.base, ("merge",)))
        next_session.observe_all(self.extra)
        self.next = next_session.freeze()
        self.next_cal = self.root / "next.qf"
        self.next_model = self.root / "next-model.qf"
        save_calibration(self.next_cal, self.next)
        compile_file(GRAPH, self.next_cal, self.next_model)

        self.base_stats = load_calibration(self.base_cal, self.graph)
        self.next_stats = load_calibration(self.next_cal, self.graph)

    def _row_report_replay(self, calibration, model, rows):
        model_obj = load_model(model)
        report = compare(self.graph, model_obj, (sample.inputs for sample in rows),
                         calibration=calibration)
        execution = ExecutionRecord.from_batch(Runner(model_obj).run_batch(
            sample.inputs for sample in rows))
        replay_result = replay(self.graph, model_obj, report, rows, calibration=calibration,
                               execution=execution, verify_integer=True)
        self.assertTrue(replay_result.matched)
        return report

    def test_each_generation_replays_against_its_own_artifacts(self):
        base_report = self._row_report_replay(self.base_stats, self.base_model, self.training)
        next_report = self._row_report_replay(self.next_stats, self.next_model, self.extra)
        self.assertNotEqual(base_report.digest, next_report.digest)

    def test_replay_rejects_a_cross_generation_calibration(self):
        model = load_model(self.next_model)
        report = compare(self.graph, model, (sample.inputs for sample in self.extra),
                         calibration=self.next_stats)
        with self.assertRaisesRegex(QuantForgeError, "calibration-identity"):
            replay(self.graph, model, report, self.extra, calibration=self.base_stats)

    def test_old_report_cannot_replay_under_new_model(self):
        base_report = compare(self.graph, load_model(self.base_model),
                              (sample.inputs for sample in self.training),
                              calibration=self.base_stats)
        with self.assertRaisesRegex(QuantForgeError, "model-identity"):
            replay(self.graph, load_model(self.next_model), base_report, self.training)


class CliTests(unittest.TestCase):
    def test_cli_supplement_and_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.qf"
            supp = root / "supp.qf"
            run = lambda *args: subprocess.run([sys.executable, "-m", "quantforge", *map(str, args)],
                                               capture_output=True)
            self.assertEqual(run("calibrate", GRAPH, TRAIN, "-o", base).returncode, 0)
            started = run("calibrate", GRAPH, EXTRA, "-o", supp, "--checkpoint", "--keep-open",
                          "--supplement", base, "--outputs", "merge")
            self.assertEqual(started.returncode, 0, started.stderr)
            base_digest = load_calibration(base, load_graph(GRAPH)).digest
            resumed = run("calibrate", GRAPH, EXTRA, "-o", supp, "--checkpoint", "--resume",
                         "--generation", base_digest)
            self.assertEqual(resumed.returncode, 0, resumed.stderr)


if __name__ == "__main__":
    unittest.main()
