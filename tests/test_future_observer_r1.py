"""No fabricated event data: structural tests only."""
import json
import tempfile
import unittest
from pathlib import Path
from tools.future_observer_r1 import (
    canonical, digest, load, write_new, commitment, balanced_allocation,
    disclosure_envelope, batch_digest, assign, resolve, audit_tachyon, PILOT_N)
from types import SimpleNamespace
from unittest.mock import patch


class ObserverReceiptTests(unittest.TestCase):
    def test_canonical_digest_stable(self):
        self.assertEqual(digest(canonical({"b": 2, "a": 1})),
                         digest(canonical({"a": 1, "b": 2})))
    def test_append_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "receipt.json"
            write_new(p, {"a": 1})
            with self.assertRaises(FileExistsError):
                write_new(p, {"a": 2})
            self.assertEqual(load(p)[0], {"a": 1})
    def test_invalid_json_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text("{")
            with self.assertRaises(json.JSONDecodeError):
                load(p)


    # Only structural fixtures. No fixture is an observation or an experimental result.
    def events(self):
        nonce = bytes(range(32))
        return {f"test-event-{i}": commitment(f"test-event-{i}", {"p": i}, nonce)
                for i in range(PILOT_N)}, nonce

    def test_public_forecast_and_self_attested_outcome_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "HOLD_NO_CONFIDENTIAL"):
            assign(SimpleNamespace())
        with self.assertRaisesRegex(ValueError, "HOLD_UNAUTHENTICATED"):
            resolve(SimpleNamespace())

    def test_balancing_is_deterministic_and_order_invariant(self):
        events, _ = self.events()
        seed = bytes(range(32))
        arms = balanced_allocation(events, seed)
        self.assertEqual(arms, balanced_allocation(dict(reversed(list(events.items()))), seed))
        self.assertEqual(list(arms.values()).count("SHOWN"), PILOT_N // 2)
        self.assertEqual(list(arms.values()).count("HIDDEN"), PILOT_N // 2)

    def test_hidden_payload_omits_secret_and_commitment_tampering_fails(self):
        events, nonce = self.events()
        seed = bytes(range(32))
        for event_id, arm in balanced_allocation(events, seed).items():
            prediction = {"p": int(event_id.split("-")[-1])}
            envelope = disclosure_envelope(events, seed, event_id, prediction, nonce)
            self.assertNotIn("nonce", envelope)
            self.assertFalse(envelope["exposure_verified"])
            self.assertFalse(envelope["causal_trial_admission"])
            self.assertEqual("forecast" in envelope, arm == "SHOWN")
            with self.assertRaisesRegex(ValueError, "FORECAST_COMMITMENT_MISMATCH"):
                disclosure_envelope(events, seed, event_id, {"p": -1}, nonce)

    def test_batch_and_seed_fail_closed(self):
        events, nonce = self.events()
        with self.assertRaisesRegex(ValueError, "FIXED_BATCH_SIZE"):
            batch_digest(dict(list(events.items())[:-1]))
        duplicate = dict(events)
        duplicate["test-event-1"] = duplicate["test-event-0"]
        with self.assertRaisesRegex(ValueError, "DUPLICATE_COMMITMENT"):
            batch_digest(duplicate)
        with self.assertRaisesRegex(ValueError, "SEED"):
            balanced_allocation(events, b"")
        with self.assertRaisesRegex(ValueError, "NONCE"):
            commitment("test-event-0", {"p": 0}, b"")

    def test_wrong_forecast_workflow_rejected_before_artifact_read(self):
        from tools import tachyon_organic_forecast_r37 as r37
        with patch.object(r37, "read", return_value={"id": 1, "path": "wrong"}), \
             patch.object(r37, "load_forecast") as load_forecast:
            with self.assertRaisesRegex(ValueError, "PRODUCER_IDENTITY_MISMATCH"):
                audit_tachyon(SimpleNamespace(run_id="1", output="unused"))
            load_forecast.assert_not_called()

if __name__ == "__main__":
    unittest.main()
