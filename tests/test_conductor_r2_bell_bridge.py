import unittest
from tools.conductor_r2_bell_bridge import observe_bell
from tools.conductor_r2_transition import seal

HEAD = "a" * 40
BASE = {"schema": "janus.bell.renewal.v1", "status": "RENEWAL_CANDIDATE",
        "main_sha": HEAD, "receipt_sha256": "b" * 64,
        "authority_delta": 0, "failure_recovery_authorized": False}


class BellBridgeTests(unittest.TestCase):
    def test_bell_candidate_is_not_training_pass(self):
        a = observe_bell(BASE, event_id="run-1", main_sha=HEAD)
        self.assertEqual(a["transition"]["state"], "HOLD")
        self.assertFalse(a["dispatch_authorized"])
        self.assertEqual(a["survive"], "NOT_EXAMINED")
        self.assertEqual(a["receipt_sha256"], seal(a["transition"]))

    def test_two_sequential_observations_are_distinct(self):
        a = observe_bell(BASE, event_id="run-1", main_sha=HEAD)
        b = observe_bell(BASE, event_id="run-2", main_sha=HEAD)
        self.assertNotEqual(a["transition"]["claim"], b["transition"]["claim"])

    def test_failed_bell_never_recovers_automatically(self):
        r = {**BASE, "status": "HOLD_DISPATCH_UNCERTAIN_NO_RETRY"}
        x = observe_bell(r, event_id="run-3", main_sha=HEAD)
        self.assertEqual(x["transition"]["state"], "HOLD")
        self.assertFalse(x["dispatch_authorized"])

    def test_stale_and_untrusted_evidence_rejected(self):
        for r in ({**BASE, "main_sha": "c"*40}, {**BASE, "receipt_sha256": "bad"},
                  {**BASE, "authority_delta": 1}, {**BASE, "failure_recovery_authorized": True}):
            with self.assertRaises(ValueError):
                observe_bell(r, event_id="run-4", main_sha=HEAD)


if __name__ == "__main__":
    unittest.main()
