
"""Tests for bounded, chunked per-layer comparison traces."""

from fractions import Fraction
import math
from pathlib import Path
import tracemalloc
import unittest

from quantforge.calibrate import CalibrationSession, read_samples
from quantforge.compare import compare, stream_compare
from quantforge.compare.analyze import ComparisonProgress
from quantforge.compare.metrics import StreamingErrorAccumulator, chunk_rows
from quantforge.compare.reference import float_reference
from quantforge.graph import QuantForgeError
from quantforge.kernel import Runner, Saturation
from quantforge.portable import load_graph
from quantforge.quant import compile_model


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class ChunkedComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = load_graph(FIXTURES / "branch.json")
        session = CalibrationSession(cls.graph)
        session.observe_all(read_samples(FIXTURES / "calibration.jsonl"))
        cls.model = compile_model(cls.graph, session.freeze()).model
        cls.inputs = [sample.inputs for sample in read_samples(FIXTURES / "evaluation.jsonl")]
        cls.names = cls.model.signal_names

    def test_chunk_size_does_not_change_report_or_verdict(self):
        baseline = compare(self.graph, self.model, self.inputs)
        baseline_dict = baseline.to_dict()
        for cap in (1, 2, 3, 4, 5, 17):
            with self.subTest(cap=cap):
                report = compare(self.graph, self.model, self.inputs, chunk_rows=cap)
                self.assertEqual(report.to_dict(), baseline_dict)
                self.assertEqual(report.passed, baseline.passed)
                self.assertEqual(report.violations, baseline.violations)
        # Explicit None and absent argument agree too.
        self.assertEqual(compare(self.graph, self.model, self.inputs,
                                 chunk_rows=None).to_dict(), baseline_dict)

    def test_layer_order_is_preserved(self):
        report = compare(self.graph, self.model, self.inputs, chunk_rows=2)
        self.assertEqual([layer.name for layer in report.layers], list(self.names))

    def test_stream_delivers_progress_per_batch_and_final_equals_compare(self):
        progress = list(stream_compare(self.graph, self.model, self.inputs, chunk_rows=2))
        self.assertEqual([item.samples for item in progress], [2, 4])
        self.assertEqual([item.batch_rows for item in progress], [2, 2])
        self.assertTrue(all(isinstance(item, ComparisonProgress) for item in progress))
        for item in progress:
            self.assertEqual(item.report.samples, item.samples)
            # Partial reports are fully readable, canonical artifacts.
            self.assertEqual(item.report.digest, item.report.digest)
            self.assertEqual([layer.name for layer in item.report.layers], list(self.names))
        self.assertEqual(progress[-1].report.to_dict(),
                         compare(self.graph, self.model, self.inputs).to_dict())

    def test_remainder_batch_is_smaller_but_complete(self):
        progress = list(stream_compare(self.graph, self.model, self.inputs, chunk_rows=3))
        self.assertEqual([item.batch_rows for item in progress], [3, 1])
        self.assertEqual(progress[-1].samples, len(self.inputs))

    def test_empty_stream_is_an_empty_observation(self):
        progress = list(stream_compare(self.graph, self.model, (), chunk_rows=4))
        self.assertEqual(len(progress), 1)
        self.assertEqual(progress[0].samples, 0)
        self.assertEqual(progress[0].batch_rows, 0)
        report = progress[0].report
        self.assertFalse(report.passed)
        self.assertTrue(all(layer.errors.maximum is None for layer in report.layers))
        self.assertTrue(all(layer.errors.mean is None for layer in report.layers))
        self.assertTrue(all(layer.errors.root_mean_square is None for layer in report.layers))
        self.assertTrue(all(layer.saturation.values == 0 for layer in report.layers))
        # compare() over an empty stream gives the same empty report.
        self.assertEqual(compare(self.graph, self.model, (), chunk_rows=4).to_dict(),
                         report.to_dict())

    def test_tail_failure_keeps_prior_reports_readable(self):
        def broken_stream():
            yield from self.inputs
            yield {"features": [1, 2]}  # missing residual -> bind fails

        generator = stream_compare(self.graph, self.model, broken_stream(), chunk_rows=2)
        first = next(generator)
        second = next(generator)
        snapshot = second.report.to_dict()
        with self.assertRaises(QuantForgeError) as caught:
            list(generator)
        self.assertEqual(caught.exception.code, "input-ports")
        # Reports yielded before the failure remain valid and unchanged.
        self.assertEqual(first.report.samples, 2)
        self.assertEqual(second.report.to_dict(), snapshot)
        self.assertEqual(second.report.digest, second.report.digest)

    def test_interleaved_comparisons_do_not_contaminate(self):
        left = stream_compare(self.graph, self.model, self.inputs[:2], chunk_rows=1)
        right = stream_compare(self.graph, self.model, self.inputs[2:], chunk_rows=1)
        l1 = next(left)
        r1 = next(right)
        l2 = next(left)
        r2 = next(right)
        self.assertEqual((l1.samples, l2.samples), (1, 2))
        self.assertEqual((r1.samples, r2.samples), (1, 2))
        self.assertEqual(l2.report.to_dict(),
                         compare(self.graph, self.model, self.inputs[:2]).to_dict())
        self.assertEqual(r2.report.to_dict(),
                         compare(self.graph, self.model, self.inputs[2:]).to_dict())
        combined = compare(self.graph, self.model, self.inputs)
        for index, name in enumerate(self.names):
            merged = Saturation().merge(l2.report.layers[index].saturation) \
                                 .merge(r2.report.layers[index].saturation)
            self.assertEqual(combined.layers[index].saturation, merged)
            self.assertEqual(
                combined.layers[index].errors.values,
                l2.report.layers[index].errors.values + r2.report.layers[index].errors.values)

    def test_runner_iter_batches_caps_rows_and_merges_saturation(self):
        runner = Runner(self.model)
        batches = list(runner.iter_batches(self.inputs, max_rows=2, trace=True))
        self.assertEqual([batch.samples for batch in batches], [2, 2])
        for batch in batches:
            self.assertLessEqual(len(batch.rows), 2)
            for row in batch.rows:
                self.assertIsNotNone(row.trace)
        full = runner.run_batch(self.inputs, trace=True)
        for name in self.names:
            merged = Saturation()
            for batch in batches:
                merged = merged.merge(batch.saturation[name])
            self.assertEqual(merged, full.saturation[name])
        self.assertEqual(list(runner.iter_batches((), max_rows=3)), [])
        with self.assertRaises(QuantForgeError):
            list(runner.iter_batches(self.inputs, max_rows=0))
        coded = list(runner.iter_batches(
            ({"features": (1, 2, 3), "residual": (1, 2)},), max_rows=1, codes=True))
        self.assertEqual(coded[0].samples, 1)

    def test_invalid_chunk_caps_are_rejected(self):
        for bad in (0, -1, 1.5, "2", 1_000_001):
            with self.subTest(bad=bad):
                with self.assertRaises(QuantForgeError):
                    compare(self.graph, self.model, self.inputs, chunk_rows=bad)
        self.assertEqual(chunk_rows(None), 0)
        self.assertEqual(chunk_rows(128), 128)

    def test_metrics_cover_max_mean_rms_saturation_and_limit(self):
        limits = {self.names[-1]: 0.0}
        report = compare(self.graph, self.model, self.inputs,
                         limits=limits, chunk_rows=2)
        last = report.layers[-1]
        self.assertTrue(last.violated)
        self.assertIn(last.name, report.violations)
        for layer in report.layers:
            stats = layer.errors
            self.assertEqual(stats.values, layer.width * report.samples)
            self.assertGreaterEqual(stats.maximum, stats.mean)
            self.assertGreaterEqual(stats.root_mean_square, stats.mean)
            self.assertGreaterEqual(stats.maximum, 0.0)
            self.assertEqual(layer.saturation.values, stats.values)
            self.assertGreaterEqual(layer.saturation.below + layer.saturation.above, 0)

    def test_streaming_peak_does_not_grow_with_sample_count(self):
        # Same graph, growing sample count; streamed peak stays bounded while
        # an all-buffer working set grows linearly.
        def rows(count):
            return ({"features": [float((i + count) % 7 - 3) for i in range(3)],
                     "residual": [float((i + count) % 5 - 2) for i in range(2)]}
                    for count in range(count))

        def streamed_peak(count):
            tracemalloc.start()
            for _ in stream_compare(self.graph, self.model, rows(count), chunk_rows=16):
                pass
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return peak

        small = streamed_peak(128)
        large = streamed_peak(1024)
        # An 8x sample increase must not multiply the comparison peak; allow
        # allocator noise but require the peak to stay effectively flat.
        self.assertLess(large, small * 2.0)

    def test_high_precision_full_population_reference(self):
        runner = Runner(self.model)
        rationals = {name: [] for name in self.names}
        production_max = {name: 0.0 for name in self.names}
        for sample in self.inputs:
            floated = float_reference(self.graph, sample)
            integer = runner.run(sample, trace=True)
            for name in self.names:
                scale = Fraction(self.model.scales[name])
                for code, ref in zip(integer.trace[name], floated[name], strict=True):
                    production_max[name] = max(
                        production_max[name], abs(ref - code * self.model.scales[name]))
                    rationals[name].append(abs(Fraction(ref) - Fraction(code) * scale))
        for cap in (1, 2, 7):
            report = compare(self.graph, self.model, self.inputs, chunk_rows=cap)
            for layer in report.layers:
                values = rationals[layer.name]
                exact_mean = sum(values, Fraction(0)) / len(values)
                exact_rms = (sum((v * v for v in values), Fraction(0)) / len(values)) ** Fraction(1, 2)
                stats = layer.errors
                self.assertEqual(stats.maximum, production_max[layer.name])
                self.assertLessEqual(abs(stats.mean - float(exact_mean)),
                                     4 * math.ulp(float(exact_mean)))
                self.assertLessEqual(abs(stats.root_mean_square - float(exact_rms)),
                                     4 * math.ulp(float(exact_rms)))

    def test_streaming_accumulator_matches_buffer_on_known_values(self):
        reference = (0.0, 1.0, -2.0, 3.5)
        candidate = (0.5, 0.5, -1.0, 3.5)
        accumulator = StreamingErrorAccumulator()
        accumulator.add(reference, candidate, "test")
        stats = accumulator.finish()
        errors = [0.5, 0.5, 1.0, 0.0]
        self.assertEqual(stats.values, 4)
        self.assertEqual(stats.maximum, max(errors))
        self.assertAlmostEqual(stats.mean, sum(errors) / 4)
        self.assertAlmostEqual(stats.root_mean_square,
                               math.sqrt(sum(e * e for e in errors) / 4))
        empty = StreamingErrorAccumulator().finish()
        self.assertEqual((empty.values, empty.maximum, empty.mean, empty.root_mean_square),
                         (0, None, None, None))


if __name__ == "__main__":
    unittest.main()
