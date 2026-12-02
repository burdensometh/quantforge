
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from quantforge.calibrate import CalibrationSession, Range, Sample, read_samples
from quantforge.calibrate.coverage import project
from quantforge.graph import Graph, QuantForgeError, evaluate
from quantforge.graph.contracts import strict_loads
from quantforge.portable import load_calibration, load_graph, open_checkpoint
from quantforge.quant import compile_model


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = load_graph(FIXTURES / "branch.json")

    def test_ports_and_layouts(self):
        self.assertEqual(self.graph.signal_names[:3], ("features", "residual", "left"))
        self.assertEqual(self.graph.nodes[0].weights.channels(), ((1, -0.5, 0.2), (-2, 0.25, 0.75)))
        self.assertEqual(self.graph.nodes[1].weights.output_axis, 0)
        self.assertEqual(self.graph.nodes[0].weights.output_axis, 1)

    def test_deterministic_identity(self):
        self.assertEqual(Graph.from_dict(self.graph.to_dict()).digest, self.graph.digest)
        changed = self.graph.to_dict()
        changed["nodes"][0]["bias"][0] = 10
        self.assertNotEqual(Graph.from_dict(changed).digest, self.graph.digest)

    def test_input_order_digest_is_a_pure_permutation(self):
        reordered = tuple(reversed(self.graph.inputs))
        expected = Graph.from_dict({**self.graph.to_dict(),
                                    "inputs": [port.to_dict() for port in reordered]})
        self.assertEqual(self.graph.digest_with_input_order(reordered), expected.digest)
        self.assertNotEqual(expected.digest, self.graph.digest)
        with self.assertRaisesRegex(QuantForgeError, "reordered ports"):
            self.graph.digest_with_input_order((self.graph.inputs[0],))

    def test_cycle_and_unknown_reference(self):
        changed = self.graph.to_dict()
        changed["nodes"][0]["inputs"] = ["left"]
        with self.assertRaisesRegex(QuantForgeError, "cycle"):
            Graph.from_dict(changed)
        changed["nodes"][0]["inputs"] = ["absent"]
        with self.assertRaisesRegex(QuantForgeError, "unknown input"):
            Graph.from_dict(changed)

    def test_topology_when_producer_follows_consumer(self):
        changed = self.graph.to_dict()
        changed["nodes"].insert(0, changed["nodes"].pop(5))
        result = Graph.from_dict(changed)
        self.assertEqual(result.ancestors(("final",)), result.signal_names)
        self.assertEqual(result.consumers()["left"], ("positive", "joined"))

    def test_float_evaluation_and_named_input_order(self):
        actual = evaluate(self.graph, {"residual": [0, 0], "features": [0, 0, 0]})
        self.assertEqual(actual.signals["left"], (0.125, -0.25))
        self.assertEqual(actual.signals["merge"], (0.125, 0.125))
        self.assertEqual(actual.outputs["final"], (0.125, -0.25, 0.125, 0.125))

    def test_wrong_input_diagnostics(self):
        with self.assertRaisesRegex(QuantForgeError, "missing=.*residual"):
            evaluate(self.graph, {"features": [0, 0, 0]})
        with self.assertRaisesRegex(QuantForgeError, "finite"):
            evaluate(self.graph, {"features": [float("inf"), 0, 0], "residual": [0, 0]})

    def test_strict_json(self):
        for raw in ('{"a":1,"a":2}', "[NaN]", b"\xff"):
            with self.subTest(raw=raw), self.assertRaises(QuantForgeError):
                strict_loads(raw, "test")

    def test_single_input_accepts_bare_vector_and_named_object(self):
        graph = Graph.from_dict({
            "version": 1, "name": "single", "inputs": [{"id": "x", "width": 3}],
            "nodes": [{"id": "y", "op": "identity", "inputs": ["x"]}], "outputs": ["y"],
        })
        bare = evaluate(graph, [1, 2, 3])
        named = evaluate(graph, {"x": [1, 2, 3]})
        self.assertEqual(bare.outputs["y"], named.outputs["y"])
        self.assertEqual(bare.outputs["y"], (1.0, 2.0, 3.0))
        with self.assertRaisesRegex(QuantForgeError, "input-ports"):
            evaluate(graph, {"x": [1, 2, 3], "extra": [0]})


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.graph = load_graph(FIXTURES / "branch.json")
        self.samples = tuple(read_samples(FIXTURES / "calibration.jsonl"))

    def test_streaming_count_ranges_and_axis(self):
        session = CalibrationSession(self.graph)
        session.observe_all(self.samples)
        state = session.freeze()
        self.assertEqual(state.samples, 4)
        self.assertEqual(state.signals["features"], Range(12, -2, 2, 3))
        self.assertEqual(state.weights["left"].axis, 1)
        self.assertEqual(state.weights["left"].channels[1].high, 0.75)
        self.assertEqual(project(self.graph, state)[-1].expected, 16)
        self.assertIs(state, session.freeze())

    def test_missing_port_fails_without_moving_statistics_and_retries(self):
        session = CalibrationSession(self.graph)
        session.observe(self.samples[0])
        before = session.state
        with self.assertRaisesRegex(QuantForgeError, "input-ports"):
            session.observe(Sample({"features": [1, 2, 3]}))
        self.assertIs(before, session.state)
        self.assertEqual(session.observe(self.samples[1]).samples, 2)

    def test_calibration_hook_does_not_accept_candidate(self):
        session = CalibrationSession(self.graph)

        def stop(stage, pending, sample):
            self.assertEqual(stage, "before-sample-acceptance")
            self.assertEqual(pending.samples, 1)
            self.assertEqual(sample.reference, "zero")
            raise InterruptedError("controlled test interruption")

        with self.assertRaises(InterruptedError):
            session.observe(self.samples[0], hook=stop)
        self.assertEqual(session.state.samples, 0)

    def test_checkpoint_interruption_and_explicit_suffix(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "state.qf")

            def stop(stage, _target, _staged):
                if armed:
                    raise InterruptedError(stage)

            armed = False
            session = open_checkpoint(path, self.graph, hook=stop)
            first = session.observe(self.samples[0])
            armed = True
            with self.assertRaises(InterruptedError):
                session.observe(self.samples[1])
            self.assertEqual(session.state.digest, first.digest)
            self.assertEqual(load_calibration(path, self.graph).digest, first.digest)
            recovered = open_checkpoint(path, self.graph, resume=True)
            recovered.observe_all(self.samples[1:])
            direct = CalibrationSession(self.graph)
            direct.observe_all(self.samples)
            self.assertEqual(recovered.freeze().digest, direct.freeze().digest)
            with self.assertRaisesRegex(QuantForgeError, "frozen"):
                open_checkpoint(path, self.graph, resume=True)

    def test_empty_and_unfrozen_cannot_compile(self):
        session = CalibrationSession(self.graph)
        with self.assertRaisesRegex(QuantForgeError, "unfinished"):
            compile_model(self.graph, session.state)
        empty = session.freeze()
        self.assertTrue(all(item.empty for item in empty.signals.values()))
        with self.assertRaisesRegex(QuantForgeError, "empty-calibration"):
            compile_model(self.graph, empty)

    def test_same_name_modified_weights_reject_cache(self):
        session = CalibrationSession(self.graph)
        modified = self.graph.to_dict()
        modified["nodes"][0]["weights"]["rows"][0][0] = 2.0
        with self.assertRaisesRegex(QuantForgeError, "graph-identity"):
            session.state.check_graph(Graph.from_dict(modified))

    def test_weight_range_with_zero_endpoint_is_validated(self):
        with self.assertRaises(QuantForgeError):
            Range.from_dict({"count": 3, "min": 0, "max": 2, "zeros": 0}, "test")

    def test_input_port_reorder_resumes_under_stored_identity(self):
        session = CalibrationSession(self.graph)
        collecting = session.observe(self.samples[0])

        document = self.graph.to_dict()
        document["inputs"] = list(reversed(document["inputs"]))
        reordered = Graph.from_dict(document)
        self.assertNotEqual(reordered.digest, collecting.graph_digest)

        resumed = CalibrationSession(reordered, collecting)
        # The session keeps the graph whose identity and order the stored
        # statistics belong to, not the caller's reordered declaration.
        self.assertEqual(resumed.graph.digest, self.graph.digest)
        self.assertEqual(resumed.graph.inputs, self.graph.inputs)
        self.assertEqual(resumed.graph.signal_names, self.graph.signal_names)
        resumed.observe_all(self.samples[1:])
        self.assertEqual(resumed.state.graph_digest, self.graph.digest)

        direct = CalibrationSession(self.graph)
        direct.observe_all(self.samples)
        self.assertEqual(resumed.freeze().digest, direct.freeze().digest)

    def test_input_port_rename_or_width_change_rejects_resume(self):
        state = CalibrationSession(self.graph)
        state.observe_all(self.samples)
        frozen = state.freeze()

        renamed = self.graph.to_dict()
        renamed["inputs"][0]["id"] = "feature_rows"
        for node in renamed["nodes"]:
            node["inputs"] = ["feature_rows" if ref == "features" else ref
                              for ref in node["inputs"]]
        with self.assertRaisesRegex(QuantForgeError, "graph-identity"):
            CalibrationSession(Graph.from_dict(renamed), frozen)

        # A width change produces a different but perfectly valid graph; it is
        # not a reordering of the stored ports and must not resume.
        narrow = {"version": 1, "name": "single", "inputs": [{"id": "x", "width": 3}],
                  "nodes": [{"id": "y", "op": "identity", "inputs": ["x"]}], "outputs": ["y"]}
        base = Graph.from_dict(narrow)
        stats = CalibrationSession(base)
        stats.observe(Sample({"x": [1, 2, 3]}))
        frozen = stats.freeze()
        wider = Graph.from_dict({**narrow, "inputs": [{"id": "x", "width": 4}]})
        with self.assertRaisesRegex(QuantForgeError, "graph-identity"):
            CalibrationSession(wider, frozen)

    def test_reordered_graph_compiles_to_stored_identity(self):
        session = CalibrationSession(self.graph)
        session.observe_all(self.samples)
        frozen = session.freeze()
        original = compile_model(self.graph, frozen).model

        document = self.graph.to_dict()
        document["inputs"] = list(reversed(document["inputs"]))
        reordered = Graph.from_dict(document)
        rebuilt = compile_model(reordered, frozen).model
        self.assertEqual(rebuilt.graph_digest, original.graph_digest)
        self.assertEqual(rebuilt.inputs, original.inputs)
        self.assertEqual(rebuilt.digest, original.digest)

    def test_prefix_preserves_order_and_counts_repeat_rows(self):
        first = CalibrationSession(self.graph)
        second = CalibrationSession(self.graph)
        first.observe_all(self.samples)
        second.observe_all(reversed(self.samples))
        self.assertEqual(first.state.signals, second.state.signals)
        self.assertNotEqual(first.state.prefix, second.state.prefix)
        self.assertEqual(first.observe(self.samples[0]).samples, 5)
