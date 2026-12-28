"""Bounded async microkernel relay contract tests."""
import unittest
from tools.essence_v23_continuous_pulse import microkernel_relay, MAX_DISPATCHES_PER_PULSE


class AsyncRelayTests(unittest.TestCase):
    def test_independent_lanes_and_no_promotion(self):
        receipt = microkernel_relay([
            {"lane": "memory_cortex_intake", "status": "HOLD_NO_NEW_INPUT"},
            {"lane": "peer_lessons", "status": "DISPATCH_REQUESTED_NOT_WORKER_PASS",
             "source_sha": "a" * 40, "last_workflow_run": 42},
        ])
        self.assertTrue(receipt["local_lanes_independent"])
        self.assertFalse(receipt["global_receipt_barrier"])
        self.assertEqual(receipt["max_dispatches_unchanged"], MAX_DISPATCHES_PER_PULSE)
        self.assertEqual(receipt["gradient_updates"], 0)
        self.assertFalse(receipt["cross_repository_write_authorized"])
        self.assertFalse(receipt["champion_promotion_authorized"])
        self.assertEqual(receipt["packets"][1]["handoff"], "AWAIT_IMMUTABLE_WORKER_RECEIPT")
        self.assertEqual(receipt["packets"][1]["admission"], "HOLD_UNVERIFIED_WORKER_OUTPUT")

    def test_unknown_lane_is_rejected(self):
        with self.assertRaises(KeyError):
            microkernel_relay([{"lane": "unknown", "status": "HOLD"}])


if __name__ == "__main__":
    unittest.main()
