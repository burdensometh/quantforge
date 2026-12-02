
"""Tests for shared-input Dense cancellation in the integer preflight.

An Add of two Dense branches on one shared input gets a tight, bias-only bound
only when both branch requantizations are exact identities that never clip and
the effective per-channel coefficients are exact opposites. Every other shape
falls back to the conservative independent-interval bound, and the integer
audit reads the preflight evidence to check reference codes.
"""

import itertools
import unittest

from quantforge.compare import audit_integer
from quantforge.graph import QuantForgeError
from quantforge.kernel import Runner
from quantforge.kernel.bounds import (
    CANCELLATION,
    CONSERVATIVE,
    INPUT,
    preflight,
)
from quantforge.quant import IntModel


def _model(weights_a, weights_b, biases, scales, *, second_input=False, width=2):
    sx, sab, sm = scales
    ports = [{"id": "x", "width": width}]
    scale_map = {"x": sx, "a": sab, "b": sab, "m": sm}
    b_input = "x"
    if second_input:
        ports.append({"id": "z", "width": width})
        scale_map["z"] = sx
        b_input = "z"
    return IntModel.from_dict({
        "name": "cancellation",
        "graph_digest": "1" * 64,
        "calibration_digest": "2" * 64,
        "scheme": "symmetric-int8",
        "rounding": "nearest-even",
        "inputs": ports,
        "outputs": ["m"],
        "scales": scale_map,
        "nodes": [
            {"id": "a", "op": "dense", "width": width, "inputs": ["x"],
             "dense": {"source_axis": 1, "weight_scales": [1.0] * width,
                       "weights": weights_a, "bias": list(biases[0])}},
            {"id": "b", "op": "dense", "width": width, "inputs": [b_input],
             "dense": {"source_axis": 1, "weight_scales": [1.0] * width,
                       "weights": weights_b, "bias": list(biases[1])}},
            {"id": "m", "op": "add", "width": width, "inputs": ["a", "b"]},
        ],
    })


class CancellationPreflightTests(unittest.TestCase):
    def setUp(self):
        # Identity rescales (all scales equal), opposed weights, small enough
        # weights that the branches never clip over x in [-20, 20].
        self.weights_a = [[1, -2], [2, 1]]
        self.weights_b = [[-1, 2], [-2, -1]]
        self.biases = ([10, -4], [20, 8])
        self.model = _model(self.weights_a, self.weights_b, self.biases,
                            (1.0, 1.0, 1.0))
        self.constraints = {"x": [[-20, 20], [-20, 20]]}

    def _merge(self, model=None, constraints=None):
        result = preflight(self.model if model is None else model,
                           self.constraints if constraints is None else constraints)
        return next(signal for signal in result.signals if signal.name == "m")

    def test_tight_bias_only_bound_when_terms_cancel(self):
        merge = self._merge()
        self.assertEqual([bound.basis for bound in merge.bounds],
                         [CANCELLATION, CANCELLATION])
        # Only the biases survive: channel 0 -> 10 + 20 = 30, channel 1 -> -4 + 8 = 4.
        self.assertEqual([bound.rounded.to_list() for bound in merge.bounds],
                         [[30, 30], [4, 4]])
        for bound in merge.bounds:
            evidence = bound.cancellation
            self.assertTrue(evidence.applicable)
            self.assertEqual(evidence.shared_input, "x")
            self.assertEqual((evidence.left_branch, evidence.right_branch), ("a", "b"))
            self.assertTrue(evidence.left_exact and evidence.right_exact)
            self.assertTrue(evidence.left_unclipped and evidence.right_unclipped)
            self.assertTrue(evidence.coefficients_opposed)

    def test_tight_bound_matches_every_attainable_trace(self):
        merge = self._merge()
        runner = Runner(self.model)
        for x0, x1 in itertools.product(range(-20, 21), repeat=2):
            trace = runner.run_codes({"x": [x0, x1]}, trace=True).trace
            for channel, code in enumerate(trace["m"]):
                bound = merge.bounds[channel].clipped
                self.assertTrue(bound.low <= code <= bound.high)
        # The cancellation bound is a singleton equal to the bias sum.
        self.assertEqual({bound.clipped.low for bound in merge.bounds}, {4, 30})

    def test_bias_is_preserved_even_when_input_cancels(self):
        # Opposed weights cancel the input; distinct nonzero biases must remain.
        model = _model([[1]], [[-1]], ([7], [-3]), (1.0, 1.0, 1.0), width=1)
        merge = self._merge(model, {"x": [[-40, 40]]})
        self.assertEqual(merge.bounds[0].basis, CANCELLATION)
        self.assertEqual(merge.bounds[0].rounded.to_list(), [4, 4])

    def test_different_input_source_falls_back_to_conservative(self):
        model = _model(self.weights_a, self.weights_b, self.biases,
                       (1.0, 1.0, 1.0), second_input=True)
        constraints = {"x": [[-20, 20], [-20, 20]],
                       "z": [[-20, 20], [-20, 20]]}
        merge = self._merge(model, constraints)
        self.assertTrue(all(bound.basis == CONSERVATIVE for bound in merge.bounds))
        evidence = merge.bounds[0].cancellation
        self.assertIsNone(evidence.shared_input)
        self.assertFalse(evidence.applicable)
        self.assertIn("share one input", merge.bounds[0].detail)

    def test_non_opposed_coefficients_fall_back(self):
        weights_b = [[-1, 2], [-2, 3]]  # channel 1 no longer opposed
        model = _model(self.weights_a, weights_b, self.biases, (1.0, 1.0, 1.0))
        merge = self._merge(model)
        self.assertEqual([bound.cancellation.coefficients_opposed for bound in merge.bounds],
                         [True, False])
        self.assertEqual([bound.basis for bound in merge.bounds],
                         [CANCELLATION, CONSERVATIVE])
        self.assertIn("opposites", merge.bounds[1].detail)

    def test_rounding_rescale_falls_back(self):
        # x scale 2, branch scale 3 gives a 2/3 rescale that rounds.
        model = _model([[1, 0], [0, 1]], [[-1, 0], [0, -1]],
                       ([5, 5], [7, 7]), (2.0, 3.0, 1.0))
        merge = self._merge(model)
        self.assertTrue(all(bound.basis == CONSERVATIVE for bound in merge.bounds))
        self.assertFalse(any(bound.cancellation.left_exact for bound in merge.bounds))
        self.assertIn("rounds", merge.bounds[0].detail)

    def test_integral_but_scaling_rescale_is_not_identity(self):
        # 2/1 rescale rounds nothing but doubles codes, so cancellation is unsound.
        model = _model([[1, 0], [0, 1]], [[-1, 0], [0, -1]],
                       ([0, 0], [0, 0]), (2.0, 1.0, 2.0))
        merge = self._merge(model)
        self.assertTrue(all(bound.basis == CONSERVATIVE for bound in merge.bounds))
        self.assertFalse(any(bound.cancellation.left_exact for bound in merge.bounds))

    def test_possible_clip_falls_back(self):
        # Large weights over the full int8 range force branch clipping.
        model = _model([[100, 0], [0, 100]], [[-100, 0], [0, -100]],
                       ([1, 1], [2, 2]), (1.0, 1.0, 1.0))
        merge = self._merge(model, None)  # default full-range constraints
        self.assertTrue(all(bound.basis == CONSERVATIVE for bound in merge.bounds))
        self.assertFalse(any(bound.cancellation.left_unclipped for bound in merge.bounds))
        self.assertIn("clip", merge.bounds[0].detail)

    def test_conservative_bound_still_covers_attainable_codes(self):
        model = _model(self.weights_a, self.weights_b, self.biases,
                       (1.0, 1.0, 1.0), second_input=True)
        constraints = {"x": [[-8, 8], [-8, 8]],
                       "z": [[-8, 8], [-8, 8]]}
        merge = self._merge(model, constraints)
        runner = Runner(model)
        for x0, x1, z0, z1 in itertools.product(range(-8, 9), repeat=4):
            trace = runner.run_codes({"x": [x0, x1], "z": [z0, z1]}, trace=True).trace
            for channel, code in enumerate(trace["m"]):
                bound = merge.bounds[channel].clipped
                self.assertTrue(bound.low <= code <= bound.high)


class PreflightEvidenceTests(unittest.TestCase):
    def test_input_and_channel_evidence_is_serializable(self):
        model = _model([[1, 0], [0, 1]], [[-1, 0], [0, -1]],
                       ([3, 3], [5, 5]), (1.0, 1.0, 1.0))
        document = preflight(model, {"x": [[-10, 10], [-10, 10]]}).to_dict(
            include_channels=True)
        signals = {entry["id"]: entry for entry in document["signals"]}
        self.assertEqual(signals["x"]["basis"], [INPUT, INPUT])
        merge_channel = signals["m"]["channels"][0]
        self.assertEqual(merge_channel["basis"], CANCELLATION)
        self.assertIsInstance(merge_channel["cancellation"], dict)
        self.assertTrue(merge_channel["cancellation"]["applicable"])

    def test_singleton_constraint_still_matches_trace(self):
        model = _model([[1, 0], [0, 1]], [[-1, 0], [0, -1]],
                       ([3, 3], [5, 5]), (1.0, 1.0, 1.0))
        codes = {"x": (7, -4)}
        constraints = {"x": [[7, 7], [-4, -4]]}
        observed = Runner(model).run_codes(codes, trace=True)
        for entry in preflight(model, constraints).signals:
            self.assertEqual(observed.trace[entry.name],
                             tuple(bound.clipped.low for bound in entry.bounds))


class IntegerAuditEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.model = _model([[1, -2], [2, 1]], [[-1, 2], [-2, -1]],
                            ([10, -4], [20, 8]), (1.0, 1.0, 1.0))
        self.constraints = {"x": [[-20, 20], [-20, 20]]}
        self.samples = [{"x": [x0, x1]}
                        for x0 in range(-20, 21, 4) for x1 in range(-20, 21, 4)]

    def test_audit_embeds_preflight_evidence_and_passes_legal_samples(self):
        result = audit_integer(self.model, self.samples, constraints=self.constraints)
        self.assertTrue(result.passed)
        self.assertEqual(result.bound_violations, ())
        self.assertIn("m", result.preflight)
        self.assertEqual([channel["basis"] for channel in result.preflight["m"]],
                         [CANCELLATION, CANCELLATION])

    def test_audit_locates_code_outside_an_over_tight_bound(self):
        # Constraints promise x == -2, but the legal samples range much wider.
        tight = {"x": [[-2, -2], [-2, -2]]}
        result = audit_integer(self.model, self.samples, constraints=tight)
        self.assertFalse(result.passed)
        self.assertIsNotNone(result.bound_violations)
        first = result.bound_violations[0]
        self.assertEqual(first.layer, "x")
        self.assertNotIn(first.code, range(-2, -1))
        self.assertEqual(first.basis, INPUT)
        # Reference-vs-execution still agrees; only the bound check fails.
        self.assertIsNone(result.first_mismatch)

    def test_audit_defaults_to_full_range_bounds(self):
        result = audit_integer(self.model, self.samples)
        self.assertTrue(result.passed)
        self.assertIn("x", result.preflight)
        self.assertEqual([channel["clipped"] for channel in result.preflight["x"]],
                         [[-127, 127], [-127, 127]])


if __name__ == "__main__":
    unittest.main()
