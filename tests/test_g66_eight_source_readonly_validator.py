"""Offline fail-closed tests: no training, no authority."""
import unittest
from tools.g66_eight_source_readonly_validator import validate


class ReadOnlyAuditTest(unittest.TestCase):
    def test_real_sources_hold(self):
        r = validate()
        self.assertEqual(r["source_count"], 8)
        self.assertTrue(r["source_identity_match"])
        self.assertEqual(r["historical_method"], "NATIVE_EXISTING_PROFILE")
        self.assertEqual(r["status"], "METHOD_ADMISSION_HOLD")
        self.assertEqual(r["semantic_duplicates"], "UNPROVEN")
        self.assertFalse(r["training_authority"])
        self.assertFalse(r["promotion_authority"])
        self.assertEqual(r["gradient_updates"], 0)


if __name__ == "__main__":
    unittest.main()
