"""Negative and positive identity-join contract tests; synthetic fixtures are tests only."""
import unittest
from tools.ocean_hereditary_receipt_join_r1 import audit, EXAMS

A, B, C, D = ("a" * 64, "b" * 64, "c" * 64, "d" * 64)


class JoinTests(unittest.TestCase):
    def fixtures(self):
        source = {"sha256": A}
        candidate = {"source_receipt_sha256": A, "source_plan_sha256": B,
                     "source_row_sha256": C, "candidate_weights_sha256": D,
                     "parent_sha256": B, "cold_readback": True,
                     "weights_changed": True, "source_role": "HISTORICAL_TRAINING_ONLY"}
        independent = {"candidate_sha256": D, "parent_sha256": B,
                       "source_isolation": "PASS", "survive_status": "PASS",
                       "maat_exams": {k: "PASS" for k in EXAMS},
                       "maat_status": "PASS", "independent_exam": True}
        return source, candidate, independent

    def test_exact_join_never_promotes(self):
        r = audit(*self.fixtures())
        self.assertEqual(r["status"], "EVIDENCE_JOIN_VERIFIED_REVIEW_ONLY")
        self.assertFalse(r["production_promotion"])
        self.assertFalse(r["training_authorized"])

    def test_missing_source_join_holds(self):
        s, c, i = self.fixtures()
        del c["source_receipt_sha256"]
        self.assertIn("SOURCE_TO_TRAINING_JOIN_MISSING", audit(s, c, i)["reasons"])

    def test_wrong_candidate_holds(self):
        s, c, i = self.fixtures()
        i["candidate_sha256"] = C
        self.assertEqual(audit(s, c, i)["status"], "HOLD")

    def test_no_exam_isolation_holds(self):
        s, c, i = self.fixtures()
        del i["source_isolation"]
        self.assertIn("EXAM_SOURCE_ISOLATION_UNVERIFIED", audit(s, c, i)["reasons"])

    def test_one_exam_hold_blocks(self):
        s, c, i = self.fixtures()
        i["maat_exams"]["AUTONOMY"] = "HOLD"
        self.assertIn("FIVE_MAAT_EXAMS_NOT_PASS", audit(s, c, i)["reasons"])

    def test_survive_hold_blocks(self):
        s, c, i = self.fixtures()
        i["survive_status"] = "HOLD"
        self.assertEqual(audit(s, c, i)["status"], "HOLD")


if __name__ == "__main__":
    unittest.main()
