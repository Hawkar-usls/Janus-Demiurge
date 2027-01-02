"""Fail-closed contract checks; not a source isolation exam or training authority."""
import json
import unittest
from pathlib import Path

P = Path("protocol/MAAT_LIFETIME_SOURCE_FUTURE_HOLDOUT_GATE_R1.json")

class LifetimeGateContract(unittest.TestCase):
    def test_no_authority_from_partial_history(self):
        x = json.loads(P.read_text())
        self.assertEqual(x["mode"], "FAIL_CLOSED_CONTRACT_ONLY")
        self.assertEqual(x["existing_maat"]["status"], "HOLD_LIFETIME_SOURCE_ISOLATION")
        self.assertEqual(x["existing_maat"]["known_collisions"], 0)
        self.assertFalse(x["admission"]["training_authorized"])
        self.assertFalse(x["promotion_authority"])
        self.assertEqual(x["gradient_updates"], 0)

    def test_required_evidence_cannot_be_omitted(self):
        x = json.loads(P.read_text())
        self.assertEqual(x["historical_inventory"]["generations"], "G1-G66")
        self.assertEqual(x["historical_inventory"]["unknown_policy"], "UNKNOWN_IS_HOLD")
        self.assertTrue(x["historical_inventory"]["must_reconstruct_executed_gradient_inputs"])
        self.assertEqual(x["historical_inventory"]["missing_receipt_policy"], "HOLD_NOT_ABSENT")
        self.assertTrue(x["future_holdout"]["freeze_before_optimizer_step"])
        self.assertTrue(x["future_holdout"]["independent_readback_required"])
        self.assertFalse(x["future_holdout"]["answer_bytes_visible_to_trainer"])
        self.assertFalse(x["future_holdout"]["answer_bytes_visible_to_ocean"])
        self.assertEqual(x["future_holdout"]["freeze_status"], "PENDING")
        self.assertEqual(x["admission"]["optimizer_steps_max"], 1)
        self.assertEqual(len(x["admission"]["requires"]), 4)
        self.assertEqual(len(x["post_step"]["independent_exams"]), 6)

if __name__ == "__main__":
    unittest.main()
