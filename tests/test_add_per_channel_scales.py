"""Per-channel scales for the two integer branches merged by Add.

Covers the channel-wise single-rounding arithmetic, persistence and
reopening verification of scales and channel order, side-named rejection
of scale-count/width mismatches before execution, and byte-for-byte
compatibility of legacy scalar-scale Add packages.
"""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest

from quantforge.calibrate import CalibrationSession, read_samples
from quantforge.compare import audit_integer
from quantforge.compare.reference import integer_reference
from quantforge.graph.contracts import QuantForgeError, content_digest
from quantforge.graph.model import Port
from quantforge.kernel import Runner
from quantforge.kernel.bounds import preflight
from quantforge.quant import AddChannelScales, IntModel, IntNode, compile_model, prepare
from quantforge.quant.numeric import nearest_even
from quantforge.portable import load_graph, load_model, save_model

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SRC = Path(__file__).resolve().parents[1] / "src"


def per_channel_raw(*, left=(0.5, 0.25, 2.0), right=(0.25, 0.5, 0.125),
                    output=(1.0, 2.0, 0.5), scales=None, widths=None,
                    block_key="add_scales", block_shape="nested",
                    include_block=True):
    widths = widths or {"a": len(left), "b": len(right), "y": len(output)}
    scales = scales if scales is not None else {"a": 1.0, "b": 1.0, "y": 1.0}
    node = {"id": "y", "op": "add", "inputs": ["a", "b"], "width": widths["y"]}
    if include_block:
        if block_shape == "flat":
            node["left_scales"] = list(left)
            node["right_scales"] = list(right)
            node["output_scales"] = list(output)
        else:
            block = {"left": list(left), "right": list(right), "output": list(output)}
            if block_key == "alias-inner":
                block = {"left_scales": list(left), "right_scales": list(right),
                         "output_scales": list(output)}
            node[block_key] = block
    return {
        "name": "per-channel-add",
        "graph_digest": "1" * 64,
        "calibration_digest": "2" * 64,
        "scheme": "symmetric-int8",
        "rounding": "nearest-even",
        "inputs": [{"id": "a", "width": widths["a"]}, {"id": "b", "width": widths["b"]}],
        "outputs": ["y"],
        "scales": scales,
        "nodes": [node],
    }


def exact_channel_code(a_code, b_code, left_scale, right_scale, output_scale):
    """Independent oracle: exact binary64 ratios, one nearest-even round."""
    from fractions import Fraction

    physical = (Fraction(a_code) * Fraction(left_scale)
                + Fraction(b_code) * Fraction(right_scale))
    ratio = physical / Fraction(output_scale)
    return max(-127, min(127, nearest_even(ratio.numerator, ratio.denominator)))


class PerChannelAddMathTests(unittest.TestCase):
    def setUp(self):
        self.a = (10, -4, 127)
        self.b = (6, 8, -127)
        self.left = (0.5, 0.25, 2.0)
        self.right = (0.25, 0.5, 0.125)
        self.output = (1.0, 2.0, 0.5)
        self.model = IntModel.from_dict(per_channel_raw(
            left=self.left, right=self.right, output=self.output))

    def test_channel_wise_sum_one_rounding_matches_oracle_and_reference(self):
        run = Runner(self.model).run_codes({"a": self.a, "b": self.b}, trace=True)
        expected = tuple(
            exact_channel_code(self.a[c], self.b[c], self.left[c],
                               self.right[c], self.output[c])
            for c in range(3)
        )
        self.assertEqual(run.codes["y"], expected)
        reference = integer_reference(self.model, {"a": self.a, "b": self.b}, codes=True)
        self.assertEqual(reference["y"].codes, run.codes["y"])
        self.assertEqual((reference["y"].below, reference["y"].above),
                         (run.saturation["y"].below, run.saturation["y"].above))
        # Dequantization uses each channel's own output scale.
        self.assertEqual(
            run.outputs["y"],
            tuple(run.codes["y"][c] * self.output[c] for c in range(3)),
        )

    def test_nearest_even_tie_is_applied_once_per_channel(self):
        raw = per_channel_raw(left=(1.0,), right=(1.0,), output=(2.0,))
        model = IntModel.from_dict(raw)
        runner = Runner(model)
        # 1 + 0 = 1 -> 1/2 = 0.5, tie rounds to even quotient 0.
        self.assertEqual(runner.run_codes({"a": (1,), "b": (0,)}).codes["y"], (0,))
        # 2 + 1 = 3 -> 3/2 = 1.5, tie rounds up to even code 2.
        self.assertEqual(runner.run_codes({"a": (2,), "b": (1,)}).codes["y"], (2,))

    def test_saturation_is_counted_per_direction_after_rounding(self):
        model = IntModel.from_dict(per_channel_raw(
            left=(1.0, 1.0), right=(1.0, 1.0), output=(0.5, 0.5)))
        run = Runner(model).run_codes({"a": (100, -100), "b": (0, 0)})
        self.assertEqual(run.codes["y"], (127, -127))
        self.assertEqual((run.saturation["y"].below, run.saturation["y"].above), (1, 1))

    def test_random_codes_agree_with_independent_integer_audit(self):
        import random

        rng = random.Random(20261202)
        rows = [
            {"a": tuple(rng.randint(-127, 127) for _ in range(4)),
             "b": tuple(rng.randint(-127, 127) for _ in range(4))}
            for _ in range(20)
        ]
        raw = per_channel_raw(
            left=tuple(rng.uniform(0.01, 3.0) for _ in range(4)),
            right=tuple(rng.uniform(0.01, 3.0) for _ in range(4)),
            output=tuple(rng.uniform(0.01, 3.0) for _ in range(4)),
            widths={"a": 4, "b": 4, "y": 4},
        )
        model = IntModel.from_dict(raw)
        audit = audit_integer(model, rows, codes=True)
        self.assertTrue(audit.passed, audit.first_mismatch)
        self.assertEqual(audit.signals_checked, 20 * len(model.widths))

    def test_preflight_singleton_matches_actual_trace(self):
        codes_a = (127, -4, 55)
        codes_b = (11, 2, -90)
        constraints = {
            "a": [[value, value] for value in codes_a],
            "b": [[value, value] for value in codes_b],
        }
        bounds = preflight(self.model, constraints)
        observed = Runner(self.model).run_codes({"a": codes_a, "b": codes_b}, trace=True)
        for signal in bounds.signals:
            self.assertEqual(
                observed.trace[signal.name],
                tuple(item.clipped.low for item in signal.bounds),
            )


class PerChannelAddArtifactTests(unittest.TestCase):
    def test_write_reopen_verifies_scales_and_channel_order(self):
        raw = per_channel_raw()
        model = IntModel.from_dict(raw)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "per-channel.qf"
            digest = save_model(path, model)

            envelope = json.loads(path.read_text())
            self.assertEqual(envelope["version"], 1)
            self.assertEqual(envelope["kind"], "quantforge.int8-model")
            wire_block = envelope["payload"]["nodes"][0]["add_scales"]
            self.assertEqual(wire_block["left"], list(model.node("y").add_scales.left))
            self.assertEqual(wire_block["right"], [0.25, 0.5, 0.125])
            self.assertEqual(wire_block["output"], [1.0, 2.0, 0.5])

            reopened = load_model(path)
            block = reopened.node("y").add_scales
            self.assertIsNotNone(block)
            self.assertEqual(block.left, (0.5, 0.25, 2.0))
            self.assertEqual(block.right, (0.25, 0.5, 0.125))
            self.assertEqual(block.output, (1.0, 2.0, 0.5))
            # Order is preserved as channel order and the digest covers it.
            self.assertEqual(reopened.digest, model.digest)
            self.assertEqual(digest, model.digest)

            repeat = Path(directory) / "repeat.qf"
            save_model(repeat, reopened)
            self.assertEqual(repeat.read_bytes(), path.read_bytes())

    def test_signal_level_scale_arrays_are_supported(self):
        left, right, output = (0.5, 0.25, 2.0), (0.25, 0.5, 0.125), (1.0, 2.0, 0.5)
        raw = per_channel_raw(include_block=False,
                              scales={"a": list(left), "b": list(right), "y": list(output)})
        model = IntModel.from_dict(raw)
        run = Runner(model).run_codes({"a": (10, -4, 127), "b": (6, 8, -127)})
        expected = (
            exact_channel_code(10, 6, left[0], right[0], output[0]),
            exact_channel_code(-4, 8, left[1], right[1], output[1]),
            exact_channel_code(127, -127, left[2], right[2], output[2]),
        )
        self.assertEqual(run.codes["y"], expected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vector-scales.qf"
            save_model(path, model)
            reopened = load_model(path)
            self.assertEqual(reopened.scales["y"], output)
            self.assertEqual(Runner(reopened).run_codes(
                {"a": (10, -4, 127), "b": (6, 8, -127)}).codes["y"], expected)

    def test_alternative_wire_shapes_canonicalize_to_same_block(self):
        shapes = [
            {"block_key": "add"},
            {"block_key": "channel_scales"},
            {"block_key": "add_scales", "block_shape": "alias-inner"},
            {"block_shape": "flat"},
        ]
        codes = {"a": (10, -4, 127), "b": (6, 8, -127)}
        expected = Runner(IntModel.from_dict(per_channel_raw())).run_codes(codes).codes["y"]
        for kwargs in shapes:
            with self.subTest(shape=kwargs):
                model = IntModel.from_dict(per_channel_raw(**kwargs))
                self.assertIsInstance(model.node("y").add_scales, AddChannelScales)
                self.assertEqual(model.node("y").to_dict()["add_scales"],
                                 {"left": [0.5, 0.25, 2.0],
                                  "right": [0.25, 0.5, 0.125],
                                  "output": [1.0, 2.0, 0.5]})
                self.assertEqual(Runner(model).run_codes(codes).codes["y"], expected)

    def test_directly_constructed_block_round_trips(self):
        block = AddChannelScales(left=(1, 2), right=(3, 4), output=(5, 6))
        self.assertEqual(block.left, (1.0, 2.0))  # canonicalized to binary64 floats
        node = IntNode("y", "add", ("a", "b"), 2, None, block)
        model = IntModel(
            name="direct", graph_digest="1" * 64, calibration_digest="2" * 64,
            inputs=(Port("a", 2), Port("b", 2)),
            nodes=(node,), outputs=("y",),
            scales={"a": 1.0, "b": 1.0, "y": 1.0},
            widths={"a": 2, "b": 2, "y": 2}, digest="")
        model.validate_layout()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "direct.qf"
            save_model(path, model)
            reopened = load_model(path)
            self.assertEqual(reopened.node("y").add_scales.output, (5.0, 6.0))


class PerChannelAddValidationTests(unittest.TestCase):
    def assert_rejected(self, raw, *fragments):
        with self.assertRaises(QuantForgeError) as ctx:
            IntModel.from_dict(raw)
        message = str(ctx.exception)
        for fragment in fragments:
            self.assertIn(fragment, message, message)
        return ctx.exception

    def test_scale_count_mismatch_names_each_side(self):
        widths = {"a": 3, "b": 3, "y": 3}
        cases = [
            (per_channel_raw(left=(0.5, 0.25), widths=widths),
             "left", "add_scales.left"),
            (per_channel_raw(right=(0.25,), widths=widths),
             "right", "add_scales.right"),
            (per_channel_raw(output=(1.0,), widths=widths),
             "output", "add_scales.output"),
        ]
        for raw, side, location in cases:
            with self.subTest(side=side):
                error = self.assert_rejected(raw, side, "scale", location)
                self.assertEqual(error.code, "scale-count")

    def test_input_width_mismatch_names_left_and_right(self):
        raw = per_channel_raw(widths={"a": 2, "b": 3, "y": 3})
        self.assert_rejected(raw, "left", "right", "width")

    def test_signal_vector_count_mismatch_is_rejected_and_names_side(self):
        raw_left = per_channel_raw(include_block=False,
                                   scales={"a": [1.0, 2.0], "b": 1.0, "y": 1.0})
        self.assert_rejected(raw_left, "scales.a", "left side", "width is 3")
        raw_right = per_channel_raw(include_block=False,
                                    scales={"a": 1.0, "b": [1.0], "y": 1.0})
        self.assert_rejected(raw_right, "scales.b", "right side", "width is 3")
        raw_output = per_channel_raw(include_block=False,
                                     scales={"a": 1.0, "b": 1.0, "y": [1.0, 2.0]})
        self.assert_rejected(raw_output, "scales.y", "output", "width is 3")

    def test_runner_rejects_inconsistent_dataclass_before_execution(self):
        model = IntModel.from_dict(per_channel_raw())
        bad_block = AddChannelScales(left=(1.0,), right=(1.0, 2.0, 3.0),
                                     output=(1.0, 2.0, 3.0))
        bad_node = IntNode("y", "add", ("a", "b"), 3, None, bad_block)
        object.__setattr__(model, "nodes", (bad_node,))
        with self.assertRaisesRegex(QuantForgeError, "add_scales.left"):
            Runner(model)

    def test_cli_rejects_mismatched_package_with_exit_2_and_side(self):
        model = IntModel.from_dict(per_channel_raw())
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            good = directory / "good.qf"
            save_model(good, model)
            tampered = json.loads(good.read_text())
            tampered["payload"]["nodes"][0]["add_scales"]["left"] = [0.5, 0.25]
            tampered["digest"] = content_digest(tampered["payload"])
            bad = directory / "bad.qf"
            bad.write_text(json.dumps(tampered))
            codes = directory / "codes.jsonl"
            codes.write_text(json.dumps({"a": [1, 2, 3], "b": [4, 5, 6]}) + "\n")
            env = {**os.environ, "PYTHONPATH": str(SRC)}
            process = subprocess.run(
                [sys.executable, "-m", "quantforge", "run", str(bad), str(codes), "--codes"],
                capture_output=True, text=True, env=env)
            self.assertEqual(process.returncode, 2, process.stdout + process.stderr)
            self.assertIn("left", process.stderr)
            self.assertIn("add_scales.left", process.stderr)


class LegacyScalarAddCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = load_graph(FIXTURES / "branch.json")
        session = CalibrationSession(cls.graph)
        session.observe_all(read_samples(FIXTURES / "calibration.jsonl"))
        cls.model = compile_model(cls.graph, session.freeze()).model
        cls.evaluation = [
            json.loads(line) for line in
            (FIXTURES / "evaluation.jsonl").read_text().splitlines() if line.strip()
        ]

    def test_compiled_branch_add_remains_scalar_and_unchanged(self):
        merge = self.model.node("merge")
        self.assertIsNone(merge.add_scales)
        plan_steps = {step.node.name: step for step in prepare(self.model).steps}
        step = plan_steps["merge"]
        self.assertIsNotNone(step.add_ratio)
        self.assertIsNone(step.add_ratios)
        self.assertIsNone(step.channel_ratios)

        # Golden integer merge codes for the shipped evaluation feed.
        golden = ((3, 3), (47, -33), (11, 49), (30, 65))
        runner = Runner(self.model)
        for row, expected in zip(self.evaluation, golden, strict=True):
            run = runner.run(row, trace=True)
            self.assertEqual(run.trace["merge"], expected)
            reference = integer_reference(self.model, row)
            self.assertEqual(reference["merge"].codes, expected)

    def test_hand_built_scalar_add_keeps_original_integer_result(self):
        raw = {
            "name": "scalar-add", "graph_digest": "1" * 64,
            "calibration_digest": "2" * 64,
            "scheme": "symmetric-int8", "rounding": "nearest-even",
            "inputs": [{"id": "a", "width": 3}, {"id": "b", "width": 3}],
            "outputs": ["y"],
            "scales": {"a": 0.5, "b": 0.25, "y": 1.0},
            "nodes": [{"id": "y", "op": "add", "inputs": ["a", "b"], "width": 3}],
        }
        model = IntModel.from_dict(raw)
        run = Runner(model).run_codes({"a": (10, -4, 127), "b": (6, 8, -127)})
        # Single combined rounding in scalar output units.
        expected = (6, 0, 32)
        self.assertEqual(run.codes["y"], expected)
        self.assertEqual(integer_reference(model, {"a": (10, -4, 127), "b": (6, 8, -127)},
                                           codes=True)["y"].codes, expected)

    def test_constant_per_channel_block_matches_scalar_path(self):
        scalar = IntModel.from_dict({
            "name": "scalar-add", "graph_digest": "1" * 64,
            "calibration_digest": "2" * 64,
            "scheme": "symmetric-int8", "rounding": "nearest-even",
            "inputs": [{"id": "a", "width": 3}, {"id": "b", "width": 3}],
            "outputs": ["y"], "scales": {"a": 0.5, "b": 0.25, "y": 1.0},
            "nodes": [{"id": "y", "op": "add", "inputs": ["a", "b"], "width": 3}],
        })
        constant = IntModel.from_dict(per_channel_raw(
            left=(0.5, 0.5, 0.5), right=(0.25, 0.25, 0.25), output=(1.0, 1.0, 1.0),
            scales={"a": 0.5, "b": 0.25, "y": 1.0}))
        codes = {"a": (10, -4, 127), "b": (6, 8, -127)}
        self.assertEqual(Runner(constant).run_codes(codes).codes["y"],
                         Runner(scalar).run_codes(codes).codes["y"])


class PerChannelAddCliTests(unittest.TestCase):
    def test_cli_run_audit_and_inspect_show_scales(self):
        model = IntModel.from_dict(per_channel_raw())
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            model_path = directory / "pc-model.qf"
            save_model(model_path, model)
            codes_path = directory / "codes.jsonl"
            codes_path.write_text(
                json.dumps({"a": [10, -4, 127], "b": [6, 8, -127]}) + "\n"
                + json.dumps({"a": [0, 0, 0], "b": [1, 2, 3]}) + "\n")
            env = {**os.environ, "PYTHONPATH": str(SRC)}

            run = subprocess.run(
                [sys.executable, "-m", "quantforge", "run", str(model_path),
                 str(codes_path), "--codes", "-o", str(directory / "run.qf")],
                capture_output=True, text=True, env=env)
            self.assertEqual(run.returncode, 0, run.stderr)
            run_payload = json.loads(run.stdout)["payload"]
            self.assertEqual(run_payload["rows"][0]["codes"]["y"], [6, 2, 127])

            audit = subprocess.run(
                [sys.executable, "-m", "quantforge", "audit-integer", str(model_path),
                 str(codes_path), "--codes"],
                capture_output=True, text=True, env=env)
            self.assertEqual(audit.returncode, 0, audit.stderr)
            self.assertTrue(json.loads(audit.stdout)["passed"])

            inspect_full = subprocess.run(
                [sys.executable, "-m", "quantforge", "inspect", "model",
                 str(model_path), "--full"],
                capture_output=True, text=True, env=env)
            self.assertEqual(inspect_full.returncode, 0, inspect_full.stderr)
            full_block = json.loads(inspect_full.stdout)["payload"]["nodes"][0]["add_scales"]
            self.assertEqual(full_block["output"], [1.0, 2.0, 0.5])

            inspect_summary = subprocess.run(
                [sys.executable, "-m", "quantforge", "inspect", "model", str(model_path)],
                capture_output=True, text=True, env=env)
            self.assertEqual(inspect_summary.returncode, 0, inspect_summary.stderr)
            summary_nodes = json.loads(inspect_summary.stdout)["nodes"]
            self.assertEqual(summary_nodes[0]["add_scales"]["left"], [0.5, 0.25, 2.0])


if __name__ == "__main__":
    unittest.main()
