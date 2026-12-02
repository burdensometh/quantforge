
from pathlib import Path
import random
import unittest

from quantforge.calibrate import CalibrationSession, Sample, read_samples
from quantforge.compare import audit_integer
from quantforge.compare.reference import integer_reference
from quantforge.graph import QuantForgeError
from quantforge.kernel import Runner
from quantforge.kernel.inspection import work
from quantforge.portable import load_graph
from quantforge.quant import IntModel, compile_model
from quantforge.quant.numeric import choose_scale, nearest_even


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class QuantizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = load_graph(FIXTURES / "branch.json")
        session = CalibrationSession(cls.graph)
        session.observe_all(read_samples(FIXTURES / "calibration.jsonl"))
        cls.stats = session.freeze()
        cls.compiled = compile_model(cls.graph, cls.stats)

    def test_compile_axis_and_code_bounds(self):
        model = self.compiled.model
        params = model.node("left").dense
        self.assertEqual(params.source_axis, 1)
        self.assertEqual(params.weights[0], (127, -64, 25))
        self.assertEqual(params.weights[1][0], -127)
        self.assertEqual(model.calibration_digest, self.stats.digest)
        self.assertEqual(self.compiled.facts.coefficients, 10)

    def test_independent_integer_audit_on_random_and_extreme_values(self):
        randomizer = random.Random(47)
        samples = [{"features": [randomizer.uniform(-20, 20) for _ in range(3)],
                    "residual": [randomizer.uniform(-20, 20) for _ in range(2)]}
                   for _ in range(24)]
        sample = {"features": [1e300, -1e300, 0], "residual": [-1e300, 1e300]}
        result = audit_integer(self.compiled.model, [*samples, sample])
        self.assertTrue(result.passed)
        self.assertEqual(result.signals_checked, 25 * len(self.compiled.model.widths))

    def test_integer_inputs_have_strict_codes(self):
        runner = Runner(self.compiled.model)
        for code in (True, 128, -128, 1.0):
            with self.subTest(code=code), self.assertRaises(QuantForgeError):
                runner.run_codes({"features": [code, 1, 2], "residual": [1, 2]})

    def test_endpoint_is_not_saturation(self):
        model = IntModel.from_dict({
            "name": "identity", "graph_digest": "1" * 64, "calibration_digest": "2" * 64,
            "scheme": "symmetric-int8", "rounding": "nearest-even",
            "inputs": [{"id": "x", "width": 6}], "outputs": ["y"],
            "scales": {"x": 0.5, "y": 1.0},
            "nodes": [{"id": "y", "op": "identity", "width": 6, "inputs": ["x"]}],
        })
        runner = Runner(model)
        row = [0.25, 0.75, -0.75, 63.5, 64, -100]
        actual = runner.run(row, trace=True)
        self.assertEqual(actual.trace["x"], (0, 2, -2, 127, 127, -127))
        self.assertEqual(actual.codes["y"], (0, 1, -1, 64, 64, -64))
        self.assertEqual(actual.saturation["x"].above, 1)
        self.assertEqual(actual.saturation["x"].below, 1)
        self.assertEqual(actual.trace["y"], integer_reference(model, row)["y"].codes)

    def test_signed_rounding(self):
        self.assertEqual([nearest_even(x, 2) for x in range(-7, 8, 2)],
                         [-4, -2, -2, 0, 0, 2, 2, 4])

    def test_scale_zero_and_unsupported_underflow(self):
        self.assertEqual(choose_scale(0, "test"), 1)
        with self.assertRaisesRegex(QuantForgeError, "scale"):
            choose_scale(float.fromhex("0x0.0000000000001p-1022"), "test")

    def test_model_schema_rejects_invalid_quant_parameters(self):
        for patch in ("axis", "width", "scale", "operator"):
            with self.subTest(patch=patch), self.assertRaises(QuantForgeError):
                raw = self.compiled.model.to_dict()
                if patch == "axis":
                    raw["nodes"][0]["dense"]["source_axis"] = 2
                elif patch == "width":
                    raw["nodes"][0]["width"] = 0
                elif patch == "scale":
                    raw["scales"]["left"] = 0
                else:
                    raw["nodes"][0]["op"] = "future-op"
                IntModel.from_dict(raw)

    def test_workload_description_uses_actual_parameters(self):
        nodes = work(self.compiled.model)
        self.assertEqual(nodes[0].coefficients, 6)
        self.assertGreater(nodes[0].accumulator_bound, 127)
        self.assertIsNone(nodes[-1].accumulator_bound)

    def test_empty_integer_batch(self):
        batch = Runner(self.compiled.model).run_batch(())
        self.assertEqual(batch.samples, 0)
        self.assertTrue(all(not item.values for item in batch.saturation.values()))
        self.assertFalse(audit_integer(self.compiled.model, ()).passed)


class FallbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = load_graph(FIXTURES / "branch.json")
        session = CalibrationSession(cls.graph)
        session.observe_all(read_samples(FIXTURES / "calibration.jsonl"))
        cls.stats = session.freeze()
        cls.plain = compile_model(cls.graph, cls.stats).model
        cls.fallback = compile_model(cls.graph, cls.stats, fallback=("left", "right")).model

    def test_plain_package_is_unchanged(self):
        self.assertEqual(self.plain.digest, "2c668a8cec0277f74ef47fe9eb6909f670431ed04a93ef45460d088f00e967c1")
        self.assertNotIn("fallback", self.plain.to_dict()["nodes"][0]["dense"])
        self.assertIsNone(self.plain.node("left").dense.fallback)

    def test_fallback_store_round_trip_and_original_weights(self):
        rebuilt = IntModel.from_dict(self.fallback.to_dict())
        self.assertEqual(rebuilt.digest, self.fallback.digest)
        stored = rebuilt.node("left").dense.fallback
        self.assertEqual(stored.weights, self.graph.nodes[0].weights.channels())
        self.assertEqual(stored.bias, self.graph.nodes[0].bias)
        self.assertIsNone(rebuilt.node("positive").dense)

    def test_fallback_execution_matches_integer_reference(self):
        rng = random.Random(11)
        rows = [{"features": [rng.uniform(-20, 20) for _ in range(3)],
                 "residual": [rng.uniform(-20, 20) for _ in range(2)]} for _ in range(16)]
        self.assertTrue(audit_integer(self.fallback, rows).passed)
        code = Runner(self.fallback)
        for row in rows[:4]:
            actual = code.run(row, trace=True)
            reference = integer_reference(self.fallback, row)
            for name in self.fallback.signal_names:
                self.assertEqual(actual.trace[name], reference[name].codes)

    def test_fallback_requantizes_at_compiled_output_scale(self):
        from fractions import Fraction
        from quantforge.kernel.ops import apply
        from quantforge.quant import prepare
        from quantforge.quant.numeric import exact_float, nearest_even
        step = next(step for step in prepare(self.fallback).steps if step.node.name == "left")
        codes, events = apply(step, ((1, 2, 3),))
        params = step.node.dense
        unit = self.fallback.scales["features"]
        accumulator = exact_float(params.fallback.bias[0])
        for code, coefficient in zip((1, 2, 3), params.fallback.weights[0], strict=True):
            accumulator += exact_float(code * unit) * exact_float(coefficient)
        target = exact_float(self.fallback.scales["left"])
        expected = max(-127, min(127, nearest_even(
            (accumulator / target).numerator, (accumulator / target).denominator)))
        self.assertEqual(codes[0], expected)
        self.assertEqual(events.values, 2)

    def test_compile_rejects_bad_fallback_names(self):
        for name, code in (("positive", "unsupported"), ("absent", "reference"),
                           ("left", "duplicate")):
            names = ("left", "left") if name == "left" else (name,)
            with self.subTest(name=name), self.assertRaisesRegex(QuantForgeError, code):
                compile_model(self.graph, self.stats, fallback=names)


def _fallback_none(model):
    return model.node("positive").dense.fallback
