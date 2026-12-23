"""R65D shadow audit must never authorize training or relabel the historical method."""
import unittest
from tools.r65d_hereditary_method_transfer_shadow import audit

class R65DHereditaryMethodTransferTest(unittest.TestCase):
    def test_real_history_is_shadow_only(self):
        report = audit()
        self.assertEqual(report["status"], "SHADOW_ONLY_NO_TRAINING_AUTHORITY")
        self.assertEqual(report["birth"]["run"], "49035906207")
        self.assertEqual(report["birth"]["executed"], "NATIVE_EXISTING_PROFILE")
        self.assertEqual(report["birth"]["executed_lr"], .0000075)
        self.assertFalse(report["transfer_probe_birth_method_eligible"])
        self.assertFalse(report["grants_training_authority"])
        self.assertFalse(report["grants_promotion_authority"])
        self.assertFalse(report["modifies_training_budget"])
        self.assertEqual([r["run"] for r in report["rejected_r65d"]],
                         ["49078977940", "49603465657"])

if __name__ == "__main__":
    unittest.main()
