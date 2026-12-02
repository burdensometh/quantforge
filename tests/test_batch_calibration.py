
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from quantforge.calibrate import BatchReceipt, CalibrationSession, Sample, read_samples
from quantforge.graph import QuantForgeError
from quantforge.portable import load_calibration, load_graph, open_checkpoint
from quantforge.quant import compile_model


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class BatchConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.graph = load_graph(FIXTURES / "branch.json")
        self.samples = tuple(read_samples(FIXTURES / "calibration.jsonl"))

    def test_batch_accepts_once_and_receipt_identifies_content(self):
        session = CalibrationSession(self.graph)
        receipt = session.observe_batch("batch-1", self.samples)
        self.assertIsInstance(receipt, BatchReceipt)
        self.assertEqual(receipt.status, "accepted")
        self.assertEqual(receipt.samples, 4)
        self.assertEqual(session.state.samples, 4)
        self.assertEqual(session.state.batches["batch-1"], receipt.digest)
        self.assertEqual(len(session.state.batches), 1)

        repeated = session.observe_batch("batch-1", self.samples)
        self.assertEqual(repeated.status, "duplicate")
        self.assertEqual(repeated.digest, receipt.digest)
        self.assertEqual(session.state.samples, 4)
        self.assertEqual(session.state.batches, {"batch-1": receipt.digest})

        direct = CalibrationSession(self.graph)
        direct.observe_all(self.samples)
        direct_state = direct.freeze()
        frozen = session.freeze()
        self.assertEqual(frozen.samples, direct_state.samples)
        self.assertEqual(frozen.prefix, direct_state.prefix)
        self.assertEqual(frozen.signals, direct_state.signals)
        self.assertEqual(frozen.weights, direct_state.weights)
        self.assertNotEqual(frozen.digest, direct_state.digest)
        self.assertEqual(direct_state.batches, {})

    def test_same_batch_id_with_different_content_conflicts(self):
        session = CalibrationSession(self.graph)
        receipt = session.observe_batch("batch-1", self.samples[:2])
        before = session.state

        with self.assertRaisesRegex(QuantForgeError, "batch-conflict"):
            session.observe_batch("batch-1", self.samples[2:])
        self.assertIs(session.state, before)
        self.assertEqual(session.state.samples, 2)
        self.assertEqual(session.state.batches, {"batch-1": receipt.digest})

        with self.assertRaisesRegex(QuantForgeError, "batch-conflict"):
            session.observe_batch("batch-1", reversed(self.samples[:2]))
        self.assertIs(session.state, before)

        session.observe_batch("batch-2", self.samples[2:])
        self.assertEqual(session.state.samples, 4)
        self.assertEqual(set(session.state.batches), {"batch-1", "batch-2"})

    def test_order_is_part_of_batch_identity(self):
        first = CalibrationSession(self.graph).observe_batch("b", self.samples)
        second = CalibrationSession(self.graph).observe_batch("b", reversed(self.samples))
        self.assertNotEqual(first.digest, second.digest)
        session = CalibrationSession(self.graph)
        session.observe_batch("b", self.samples)
        with self.assertRaisesRegex(QuantForgeError, "batch-conflict"):
            session.observe_batch("b", reversed(self.samples))

    def test_empty_and_invalid_batch_identifiers_are_rejected(self):
        session = CalibrationSession(self.graph)
        with self.assertRaisesRegex(QuantForgeError, "batch-empty"):
            session.observe_batch("b", ())
        self.assertEqual(session.state.samples, 0)
        self.assertEqual(session.state.batches, {})
        with self.assertRaisesRegex(QuantForgeError, "identifier"):
            session.observe_batch("1-bad", self.samples)

    def test_failed_batch_leaves_statistics_untouched(self):
        session = CalibrationSession(self.graph)
        session.observe_batch("good", self.samples[:1])
        before = session.state
        bad = [self.samples[1], Sample({"features": [1, 2, 3]})]
        with self.assertRaises(QuantForgeError):
            session.observe_batch("broken", bad)
        self.assertIs(session.state, before)
        self.assertEqual(session.state.samples, 1)
        self.assertNotIn("broken", session.state.batches)
        session.observe_batch("retry", bad[:1])
        self.assertEqual(session.state.samples, 2)

    def test_checkpoint_holds_only_whole_confirmed_batches(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "state.qf")

            def stop(stage, _target, _staged):
                if armed:
                    raise InterruptedError(stage)

            armed = False
            session = open_checkpoint(path, self.graph, hook=stop)
            session.observe_batch("first", self.samples[:2])
            self.assertEqual(load_calibration(path, self.graph).samples, 2)
            self.assertEqual(load_calibration(path, self.graph).batches.keys(), {"first"})

            armed = True
            with self.assertRaises(InterruptedError):
                session.observe_batch("second", self.samples[2:])
            self.assertEqual(session.state.samples, 2)
            reopened_state = load_calibration(path, self.graph)
            self.assertEqual(reopened_state.samples, 2)
            self.assertEqual(reopened_state.batches.keys(), {"first"})
            self.assertNotIn("second", reopened_state.batches)

            recovered = open_checkpoint(path, self.graph, resume=True)
            receipt = recovered.observe_batch("second", self.samples[2:])
            self.assertEqual(receipt.status, "accepted")
            self.assertEqual(recovered.state.samples, 4)

            again = recovered.observe_batch("first", self.samples[:2])
            self.assertEqual(again.status, "duplicate")
            self.assertEqual(recovered.state.samples, 4)

            direct = CalibrationSession(self.graph)
            direct.observe_all(self.samples)
            recovered_state = recovered.freeze()
            direct_state = direct.freeze()
            self.assertEqual(recovered_state.samples, direct_state.samples)
            self.assertEqual(recovered_state.prefix, direct_state.prefix)
            self.assertEqual(recovered_state.signals, direct_state.signals)
            self.assertEqual(recovered_state.batches.keys(), {"first", "second"})
            self.assertEqual(direct_state.batches, {})

    def test_batch_persistence_round_trip_and_legacy_payload(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, "state.qf")
            session = open_checkpoint(path, self.graph)
            receipt = session.observe_batch("batch-1", self.samples)
            stored = load_calibration(path, self.graph)
            self.assertEqual(stored.batches, {"batch-1": receipt.digest})

            import json
            envelope = json.loads(path.read_bytes())
            del envelope["payload"]["batches"]
            from quantforge.graph.contracts import content_digest
            from quantforge.portable.io import write_document
            envelope["digest"] = content_digest(envelope["payload"])
            write_document(path, envelope)
            legacy = load_calibration(path, self.graph)
            self.assertEqual(legacy.batches, {})
            self.assertEqual(legacy.samples, 4)
            self.assertNotIn("batches", legacy.to_dict())

        plain = CalibrationSession(self.graph)
        plain.observe_all(self.samples)
        plain.freeze()
        self.assertNotIn("batches", plain.state.to_dict())

    def test_ledger_without_samples_is_rejected(self):
        from quantforge.calibrate import Calibration
        from quantforge.calibrate.samples import EMPTY_PREFIX
        session = CalibrationSession(self.graph)
        session.observe_batch("b", self.samples[:1])
        document = session.state.to_dict()
        document["samples"] = 0
        document["prefix"] = EMPTY_PREFIX
        for signal in document["signals"].values():
            signal["count"] = 0
            signal["min"] = None
            signal["max"] = None
            signal["zeros"] = 0
        with self.assertRaisesRegex(QuantForgeError, "batch-ledger"):
            Calibration.from_dict(document)

    def test_freeze_and_compile_use_only_confirmed_statistics(self):
        session = CalibrationSession(self.graph)
        session.observe_batch("first", self.samples[:2])
        frozen = session.freeze()
        self.assertEqual(frozen.samples, 2)
        with self.assertRaisesRegex(QuantForgeError, "frozen"):
            session.observe_batch("later", self.samples[2:])
        self.assertEqual(session.state.samples, 2)
        compiled = compile_model(self.graph, frozen)
        reference = CalibrationSession(self.graph)
        reference.observe_all(self.samples[:2])
        reference_model = compile_model(self.graph, reference.freeze()).model
        payload = compiled.model.to_dict()
        expected = reference_model.to_dict()
        self.assertEqual(payload["scales"], expected["scales"])
        self.assertEqual(payload["nodes"], expected["nodes"])
        self.assertNotEqual(compiled.model.calibration_digest,
                            reference_model.calibration_digest)

    def test_plain_streaming_keeps_original_behavior(self):
        session = CalibrationSession(self.graph)
        session.observe_all(self.samples)
        state = session.freeze()
        self.assertEqual(state.samples, 4)
        self.assertEqual(state.batches, {})
        stream = CalibrationSession(self.graph)
        stream.observe_all(self.samples)
        self.assertEqual(stream.freeze().digest, state.digest)

    def test_mixed_streaming_and_batches_share_one_evidence_chain(self):
        batched = CalibrationSession(self.graph)
        batched.observe(self.samples[0])
        batched.observe_batch("b", self.samples[1:3])
        batched.observe(self.samples[3])
        plain = CalibrationSession(self.graph)
        plain.observe_all(self.samples)
        self.assertEqual(batched.state.prefix, plain.state.prefix)
        self.assertEqual(batched.state.signals, plain.state.signals)
        self.assertNotEqual(batched.freeze().digest, plain.freeze().digest)
        self.assertEqual(tuple(batched.state.batches), ("b",))


if __name__ == "__main__":
    unittest.main()
