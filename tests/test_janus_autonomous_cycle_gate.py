"""Negative tests for autonomous gate; no mock success is training evidence."""
import unittest
from tools.janus_autonomous_cycle_gate import decide, REQUIRED_EXAMS

A, B, C = "a" * 40, "b" * 40, "c" * 40

def evidence(**overrides):
    args = dict(producer_sha=A, verifier_sha=B, source_sha=C,
                current_source_sha=C, checks={k: True for k in REQUIRED_EXAMS},
                trusted_verifier=True, source_receipt_verified=True,
                already_executed=False, publication_only=True)
    args.update(overrides)
    return decide(**args)

class TestAutonomousGate(unittest.TestCase):
    def test_pass_without_human_review(self):
        result = evidence()
        self.assertEqual(result.status, "PASS")
        self.assertTrue(result.may_advance)
        self.assertFalse(result.training_authority)
        self.assertFalse(result.promotion_authority)

    def test_self_verification_denied(self):
        self.assertEqual(evidence(verifier_sha=A).reason, "SELF_VERIFICATION")

    def test_stale_source_denied(self):
        self.assertEqual(evidence(current_source_sha=A).reason, "STALE_SOURCE")

    def test_untrusted_receipt_denied(self):
        self.assertEqual(evidence(source_receipt_verified=False).status, "HOLD")

    def test_untrusted_verifier_denied(self):
        self.assertEqual(evidence(trusted_verifier=False).status, "HOLD")

    def test_replay_denied(self):
        self.assertEqual(evidence(already_executed=True).reason, "REPLAY_DENIED")

    def test_each_required_exam_fail_closed(self):
        for key in REQUIRED_EXAMS:
            checks = {k: True for k in REQUIRED_EXAMS}
            checks[key] = False
            with self.subTest(key=key):
                self.assertEqual(evidence(checks=checks).status, "HOLD")

    def test_missing_exam_denied(self):
        self.assertEqual(evidence(checks={}).status, "HOLD")

    def test_no_training_or_promotion_authority(self):
        self.assertEqual(evidence(publication_only=False).reason, "AUTHORITY_SCOPE_DENIED")

    def test_invalid_sha_denied(self):
        self.assertEqual(evidence(producer_sha="invalid").reason, "INVALID_SHA")

if __name__ == "__main__":
    unittest.main()
