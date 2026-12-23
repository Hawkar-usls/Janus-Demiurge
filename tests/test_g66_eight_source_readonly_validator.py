"""Offline fail-closed tests: no training, no authority."""
import unittest
from tools.g66_eight_source_readonly_validator import validate, inspect_exam_manifest, inspect_recovery


class ReadOnlyAuditTest(unittest.TestCase):
    def test_exam_overlap_rejected_even_with_fake_signature(self):
        forged = {"source_roots": ["root-a"], "independent_authority": True,
                  "signature_verified": True, "complete": True}
        self.assertEqual(inspect_exam_manifest(forged, ["root-a"]), "FAIL_SOURCE_ROOT_OVERLAP")
        self.assertIn("UNPROVEN", inspect_exam_manifest(forged, ["root-b"]))

    def test_duplicate_exam_roots_rejected(self):
        self.assertEqual(inspect_exam_manifest({"source_roots": ["a", "a"]}, ["b"]),
                         "FAIL_EXAM_DUPLICATE_ROOTS")

    def test_recovery_forged_checkpoint_rejected(self):
        self.assertEqual(inspect_recovery({"g66_checkpoint_sha256": "wrong"}, "expected"),
                         "FAIL_G66_CHECKPOINT_MISMATCH")

    def test_recovery_self_report_never_grants_authority(self):
        receipt = {"schema": "janus.native.g66.state_recovery.audit.r1",
                   "g66_checkpoint_sha256": "expected",
                   "optimizer": {"kind": "AdamW", "restored_exactly": True},
                   "rng": {"restored_exactly": True, "python_state_sha256": "x",
                           "torch_state_sha256": "y", "batch_state_sha256": "z"}}
        self.assertIn("UNPROVEN", inspect_recovery(receipt, "expected"))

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
