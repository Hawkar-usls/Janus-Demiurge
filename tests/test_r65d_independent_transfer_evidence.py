import unittest
from tools.r65d_independent_transfer_evidence import assess

class R65DIndependentTransferEvidenceTest(unittest.TestCase):
    def test_historical_identity_and_fail_closed(self):
        r = assess()
        self.assertEqual(r["birth_method"], "NATIVE_EXISTING_PROFILE")
        self.assertEqual(r["status"], "METHOD_ADMISSION_HOLD")
        self.assertFalse(r["independent_transfer_proven"])
        self.assertFalse(r["grants_training_authority"])
        self.assertFalse(r["grants_promotion_authority"])
        self.assertFalse(r["modifies_training_budget"])
        self.assertEqual(r["gradient_updates_executed"], 0)
        self.assertIn("parent_adamw_moments_sha256", r["missing_evidence"])
        self.assertIn("parent_torch_rng_sha256", r["missing_evidence"])
        self.assertIn("independent_replay_comparison", r["missing_evidence"])
        self.assertFalse(r["continuity_receipt_is_full_optimizer_rng_proof"])

if __name__ == "__main__":
    unittest.main()
