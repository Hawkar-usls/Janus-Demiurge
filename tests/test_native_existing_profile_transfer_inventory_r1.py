import unittest
from tools.native_existing_profile_transfer_inventory_r1 import inspect

class TransferInventoryTest(unittest.TestCase):
    def test_historical_identity_and_fail_closed(self):
        r = inspect()
        self.assertEqual(r["historical_method"], "NATIVE_EXISTING_PROFILE")
        self.assertEqual(r["birth_run"], "49035906207")
        self.assertEqual(r["method_admission"], "HOLD")
        self.assertFalse(r["method_transfer_verified"])
        self.assertFalse(r["training_authority"])
        self.assertFalse(r["independent_attestation_verified_by_this_audit"])
        self.assertEqual(r["gradient_updates"], 0)
        self.assertEqual(r["g67"], "HOLD")
        self.assertEqual(len(r["rejected_trials_preserved"]), 2)

if __name__ == "__main__":
    unittest.main()
