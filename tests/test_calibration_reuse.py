
"""Tests for per-signal provenance calibration caches and v1 migration."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from quantforge.calibrate import CALIBRATION_VERSION, CalibrationSession, read_samples
from quantforge.calibrate.reuse import build_reused_state, feed_identity, plan_reuse
from quantforge.calibrate.reuse import retained_from_state
from quantforge.graph import Graph, QuantForgeError
from quantforge.graph.contracts import content_digest
from quantforge.graph.provenance import provenance_map, weight_provenance
from quantforge.portable import load_calibration, load_calibration_cache, migrate_calibration
from quantforge.portable import open_checkpoint, save_calibration
from quantforge.portable.io import atomic_bytes, json_bytes, read_envelope
from quantforge.quant import compile_model


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
CALIBRATION_KIND = "quantforge.calibration"


def modified_graph(graph: Graph, mutate) -> Graph:
    document = graph.to_dict()
    mutate(document)
    return Graph.from_dict(document)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph.from_dict(json.loads((FIXTURES / "branch.json").read_text()))

    def test_provenance_is_deterministic_and_covers_all_signals(self):
        first = provenance_map(self.graph)
        second = provenance_map(Graph.from_dict(self.graph.to_dict()))
        self.assertEqual(dict(first), dict(second))
        self.assertEqual(tuple(first), self.graph.signal_names)

    def test_input_provenance_uses_port_identity(self):
        # Re-declaring an equivalent port yields the same provenance.
        equivalent = Graph.from_dict(self.graph.to_dict())
        self.assertEqual(provenance_map(equivalent)["features"],
                         provenance_map(self.graph)["features"])
        # Adding an unrelated input port does not change existing ports.
        document = self.graph.to_dict()
        document["inputs"].append({"id": "extra", "width": 1})
        document["nodes"].insert(0, {"id": "tag", "op": "identity", "inputs": ["extra"]})
        with_extra = Graph.from_dict(document)
        self.assertEqual(provenance_map(with_extra)["features"],
                         provenance_map(self.graph)["features"])

    def test_weight_change_invalidates_own_and_downstream_provenance(self):
        changed = modified_graph(
            self.graph, lambda doc: doc["nodes"][0]["weights"]["rows"][0].__setitem__(0, 2.0))
        before = provenance_map(self.graph)
        after = provenance_map(changed)
        untouched = {"features", "residual", "right"}
        for name in self.graph.signal_names:
            if name in untouched:
                self.assertEqual(after[name], before[name], name)
            else:
                self.assertNotEqual(after[name], before[name], name)
        producers = changed.producers()
        self.assertNotEqual(
            weight_provenance(producers["left"], after),
            weight_provenance(self.graph.producers()["left"], before))

    def test_operator_contract_reorder_invalidates_node_and_downstream(self):
        changed = modified_graph(
            self.graph, lambda doc: doc["nodes"][4].__setitem__("inputs", ["merge", "left"]))
        before = provenance_map(self.graph)
        after = provenance_map(changed)
        self.assertEqual(after["merge"], before["merge"])
        self.assertNotEqual(after["joined"], before["joined"])
        self.assertNotEqual(after["final"], before["final"])


def write_v1_cache(path: Path, graph: Graph, samples) -> tuple[str, object]:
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
    document = {"version": 1, "kind": CALIBRATION_KIND,
                "digest": content_digest(payload), "payload": payload}
    atomic_bytes(path, json_bytes(document) + b"\n")
    return path.read_bytes(), payload


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph.from_dict(json.loads((FIXTURES / "branch.json").read_text()))
        self.samples = tuple(read_samples(FIXTURES / "calibration.jsonl"))

    def test_v1_cache_stays_readable_and_loads_with_provenance(self):
        with TemporaryDirectory() as temp:
            v1 = Path(temp, "v1.qf")
            write_v1_cache(v1, self.graph, self.samples)
            self.assertEqual(read_envelope(v1, CALIBRATION_KIND).version, 1)
            loaded = load_calibration(v1, self.graph)
            self.assertEqual(loaded.version, CALIBRATION_VERSION)
            expected = CalibrationSession(self.graph)
            expected.observe_all(self.samples)
            self.assertEqual(loaded.digest, expected.freeze().digest)

    def test_v1_cache_requires_its_graph_to_load(self):
        with TemporaryDirectory() as temp:
            v1 = Path(temp, "v1.qf")
            write_v1_cache(v1, self.graph, self.samples)
            with self.assertRaisesRegex(QuantForgeError, "graph-identity"):
                load_calibration(v1)
            changed = modified_graph(
                self.graph, lambda doc: doc["nodes"][1].__setitem__("bias", [0.0, 0.5]))
            with self.assertRaisesRegex(QuantForgeError, "graph-identity"):
                load_calibration(v1, changed)

    def test_migration_is_deterministic_and_leaves_source_readable(self):
        with TemporaryDirectory() as temp:
            v1 = Path(temp, "v1.qf")
            original_bytes, _ = write_v1_cache(v1, self.graph, self.samples)
            first = Path(temp, "v2a.qf")
            second = Path(temp, "v2b.qf")
            result = migrate_calibration(v1, first, self.graph)
            self.assertEqual(result.source_version, 1)
            migrate_calibration(v1, second, self.graph)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(v1.read_bytes(), original_bytes)
            envelope = json.loads(first.read_bytes())
            self.assertEqual(envelope["version"], CALIBRATION_VERSION)
            self.assertEqual(envelope["digest"], content_digest(envelope["payload"]))

    def test_interrupted_migration_keeps_the_v1_cache_intact(self):
        with TemporaryDirectory() as temp:
            v1 = Path(temp, "v1.qf")
            original_bytes, _ = write_v1_cache(v1, self.graph, self.samples)
            target = Path(temp, "v2.qf")

            def abort(stage, destination, staged):
                self.assertEqual(stage, "before-replace")
                raise InterruptedError(stage)

            with self.assertRaises(InterruptedError):
                migrate_calibration(v1, target, self.graph, hook=abort)
            self.assertFalse(target.exists())
            self.assertEqual(v1.read_bytes(), original_bytes)
            # Retrying from the same v1 starting point means the same result.
            result = migrate_calibration(v1, target, self.graph)
            self.assertEqual(load_calibration(target).digest, result.digest)

    def test_migrating_an_already_v2_cache_is_idempotent(self):
        with TemporaryDirectory() as temp:
            v1 = Path(temp, "v1.qf")
            write_v1_cache(v1, self.graph, self.samples)
            v2 = Path(temp, "v2.qf")
            migrate_calibration(v1, v2, self.graph)
            again = Path(temp, "v2-again.qf")
            result = migrate_calibration(v2, again, self.graph)
            self.assertEqual(result.source_version, CALIBRATION_VERSION)
            self.assertEqual(v2.read_bytes(), again.read_bytes())

    def test_migration_rejects_aliased_paths(self):
        with TemporaryDirectory() as temp:
            v1 = Path(temp, "v1.qf")
            write_v1_cache(v1, self.graph, self.samples)
            with self.assertRaisesRegex(QuantForgeError, "path-conflict"):
                migrate_calibration(v1, v1, self.graph)


class ReusePlanningTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph.from_dict(json.loads((FIXTURES / "branch.json").read_text()))
        self.samples = tuple(read_samples(FIXTURES / "calibration.jsonl"))
        session = CalibrationSession(self.graph)
        session.observe_all(self.samples)
        self.cache = session.freeze()
        self.prefix, self.count = feed_identity(self.graph, self.samples)

    def test_identical_graph_and_feed_reuses_everything(self):
        plan = plan_reuse(self.graph, self.cache, prefix=self.prefix, samples=self.count)
        self.assertTrue(plan.data_match)
        self.assertTrue(plan.fully_reusable)
        self.assertEqual(plan.stale_signals, ())
        self.assertEqual(set(plan.reusable_weights), {"left", "right"})

    def test_changed_branch_only_invalidates_its_subtree(self):
        changed = modified_graph(
            self.graph, lambda doc: doc["nodes"][1].__setitem__("bias", [0.0, 0.5]))
        prefix, count = feed_identity(changed, self.samples)
        plan = plan_reuse(changed, self.cache, prefix=prefix, samples=count)
        self.assertEqual(plan.reusable_signals,
                         ("features", "residual", "left", "positive"))
        self.assertEqual(plan.stale_signals, ("right", "merge", "joined", "final"))
        self.assertEqual(plan.reusable_weights, ("left",))
        self.assertEqual(plan.stale_weights, ("right",))

    def test_data_identity_mismatch_forces_full_recollection(self):
        other_feed = tuple(read_samples(FIXTURES / "evaluation.jsonl"))
        prefix, count = feed_identity(self.graph, other_feed)
        plan = plan_reuse(self.graph, self.cache, prefix=prefix, samples=count)
        self.assertFalse(plan.data_match)
        self.assertEqual(plan.stale_signals, self.graph.signal_names)
        self.assertEqual(plan.reusable_signals, ())

    def test_layout_change_invalidates_dense_weights(self):
        # The provenance contract records the physical layout, so flipping
        # the layout flag changes the Dense identity even before execution.
        document = self.graph.to_dict()
        document["nodes"][1]["weights"]["layout"] = "in-out"
        # Bypass the full shape validation: provenance is a content identity
        # over the declared contract and does not depend on shape checks.
        from quantforge.graph.model import Node
        node = Node.from_dict(document["nodes"][1], "graph.nodes.1")
        after = weight_provenance(node, provenance_map(self.graph))
        before = weight_provenance(self.graph.producers()["right"],
                                   provenance_map(self.graph))
        self.assertNotEqual(after, before)


class ReuseSessionTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph.from_dict(json.loads((FIXTURES / "branch.json").read_text()))
        self.samples = tuple(read_samples(FIXTURES / "calibration.jsonl"))
        session = CalibrationSession(self.graph)
        session.observe_all(self.samples)
        self.cache = session.freeze()

    def test_partial_reuse_reproduces_a_fresh_calibration(self):
        changed = modified_graph(
            self.graph, lambda doc: doc["nodes"][1].__setitem__("bias", [0.0, 0.5]))
        prefix, count = feed_identity(changed, self.samples)
        plan = plan_reuse(changed, self.cache, prefix=prefix, samples=count)
        seed = build_reused_state(changed, self.cache, plan)
        self.assertEqual(seed.samples, 0)
        self.assertTrue(seed.entries["right"].range.empty)
        self.assertFalse(seed.entries["features"].range.empty)
        session = CalibrationSession(changed, seed, plan=plan)
        session.observe_all(self.samples)
        frozen = session.freeze()
        fresh = CalibrationSession(changed)
        fresh.observe_all(self.samples)
        expected = fresh.freeze()
        self.assertEqual(frozen.digest, expected.digest)
        # Retained evidence is byte-for-byte the cached range.
        self.assertEqual(frozen.entries["features"].range,
                         self.cache.entries["features"].range)
        # And the compiled model matches compiling the fresh calibration.
        self.assertEqual(compile_model(changed, frozen).model.digest,
                         compile_model(changed, expected).model.digest)

    def test_partial_coverage_cannot_freeze_or_compile(self):
        changed = modified_graph(
            self.graph, lambda doc: doc["nodes"][1].__setitem__("bias", [0.0, 0.5]))
        prefix, count = feed_identity(changed, self.samples)
        plan = plan_reuse(changed, self.cache, prefix=prefix, samples=count)
        session = CalibrationSession(
            changed, build_reused_state(changed, self.cache, plan), plan=plan)
        session.observe(self.samples[0])
        with self.assertRaisesRegex(QuantForgeError, "coverage"):
            session.freeze()
        with self.assertRaisesRegex(QuantForgeError, "coverage"):
            compile_model(changed, session.state)

    def test_reused_seed_rejects_wrong_provenance(self):
        changed = modified_graph(
            self.graph, lambda doc: doc["nodes"][1].__setitem__("bias", [0.0, 0.5]))
        prefix, count = feed_identity(changed, self.samples)
        plan = plan_reuse(changed, self.cache, prefix=prefix, samples=count)
        seed = build_reused_state(changed, self.cache, plan)
        with self.assertRaisesRegex(QuantForgeError, "provenance"):
            CalibrationSession(self.graph, seed, plan=plan)

    def test_retained_signal_ranges_are_not_reobserved(self):
        changed = modified_graph(
            self.graph, lambda doc: doc["nodes"][1].__setitem__("bias", [0.0, 0.5]))
        prefix, count = feed_identity(changed, self.samples)
        plan = plan_reuse(changed, self.cache, prefix=prefix, samples=count)
        session = CalibrationSession(
            changed, build_reused_state(changed, self.cache, plan), plan=plan)
        session.observe_all(self.samples)
        frozen = session.freeze()
        for name in plan.reusable_signals:
            self.assertEqual(frozen.entries[name].range, self.cache.entries[name].range)

    def test_retained_from_state_detects_partial_checkpoint(self):
        changed = modified_graph(
            self.graph, lambda doc: doc["nodes"][1].__setitem__("bias", [0.0, 0.5]))
        prefix, count = feed_identity(changed, self.samples)
        plan = plan_reuse(changed, self.cache, prefix=prefix, samples=count)
        seed = build_reused_state(changed, self.cache, plan)
        self.assertEqual(set(retained_from_state(changed, seed)),
                         set(plan.reusable_signals))


class StoredReuseTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph.from_dict(json.loads((FIXTURES / "branch.json").read_text()))
        self.samples = tuple(read_samples(FIXTURES / "calibration.jsonl"))
        self.changed = modified_graph(
            self.graph, lambda doc: doc["nodes"][1].__setitem__("bias", [0.0, 0.5]))
        self.feed = FIXTURES / "calibration.jsonl"

    def _v2_cache(self, directory: Path) -> Path:
        cache = Path(directory, "cache.qf")
        session = CalibrationSession(self.graph)
        session.observe_all(self.samples)
        save_calibration(cache, session.freeze())
        return cache

    def test_load_v2_cache_across_graphs_uses_provenance_not_graph_digest(self):
        with TemporaryDirectory() as temp:
            cache = self._v2_cache(Path(temp))
            loaded = load_calibration_cache(cache, self.changed)
            prefix, count = feed_identity(self.changed, self.samples)
            plan = plan_reuse(self.changed, loaded, prefix=prefix, samples=count)
            self.assertFalse(plan.same_graph)
            self.assertEqual(plan.stale_signals, ("right", "merge", "joined", "final"))

    def test_v1_cache_cannot_back_cross_graph_reuse_without_migration(self):
        with TemporaryDirectory() as temp:
            v1 = Path(temp, "v1.qf")
            write_v1_cache(v1, self.graph, self.samples)
            with self.assertRaisesRegex(QuantForgeError, "graph-identity"):
                load_calibration_cache(v1, self.changed)

    def test_checkpoint_reuse_interruption_and_resume(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            cache = self._v2_cache(directory)
            target = directory / "checkpoint.qf"
            armed = {"on": False}

            def hook(stage, _target, _staged):
                if armed["on"]:
                    raise InterruptedError(stage)

            session = open_checkpoint(target, self.changed, reuse_path=cache,
                                      samples_path=self.feed, hook=hook)
            session.observe(self.samples[0])
            armed["on"] = True
            with self.assertRaises(InterruptedError):
                session.observe(self.samples[1])
            on_disk = load_calibration(target, self.changed)
            self.assertEqual(on_disk.samples, 1)
            self.assertFalse(on_disk.entries["features"].range.empty)
            # The stale subtree has one re-observed row committed, but is
            # still far short of full four-sample coverage.
            self.assertEqual(on_disk.entries["right"].range.count,
                             self.changed.widths["right"])
            resumed = open_checkpoint(target, self.changed, resume=True)
            resumed.observe_all(self.samples[1:])
            frozen = resumed.freeze()
            fresh = CalibrationSession(self.changed)
            fresh.observe_all(self.samples)
            self.assertEqual(frozen.digest, fresh.freeze().digest)

    def test_reuse_checkpoint_rejects_resume_flag_at_start(self):
        with TemporaryDirectory() as temp:
            cache = self._v2_cache(Path(temp))
            target = Path(temp, "checkpoint.qf")
            with self.assertRaisesRegex(QuantForgeError, "resume"):
                open_checkpoint(target, self.changed, resume=True, reuse_path=cache,
                                samples_path=self.feed)

    def test_keep_open_reuse_checkpoint_stays_collecting(self):
        from quantforge.workflow import reuse_calibration
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            cache = self._v2_cache(directory)
            target = directory / "checkpoint.qf"
            changed_path = directory / "modified.json"
            changed_path.write_text(json.dumps(self.changed.to_dict()))
            result = reuse_calibration(
                changed_path, self.feed, cache, target,
                checkpoint=True, keep_open=True)
            self.assertEqual(result.state.status, "collecting")
            self.assertEqual(result.state.samples, len(self.samples))
            on_disk = load_calibration(target, self.changed)
            self.assertFalse(on_disk.frozen)
            # A normal resume of that checkpoint with an empty suffix freezes it.
            resumed = open_checkpoint(target, self.changed, resume=True)
            frozen = resumed.freeze()
            fresh = CalibrationSession(self.changed)
            fresh.observe_all(self.samples)
            self.assertEqual(frozen.digest, fresh.freeze().digest)


if __name__ == "__main__":
    unittest.main()
