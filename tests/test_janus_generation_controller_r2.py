"""R2 negative tests: source admission is mandatory for promotion eligibility."""
import tempfile
import unittest
from pathlib import Path
from tools.janus_generation_controller_r1 import digest, enforce_r2_ocean_admission

P = "a" * 64
C = "b" * 64

class OceanAdmissionGateTests(unittest.TestCase):
    def eligible(self):
        return {"decision": "ELIGIBLE_FOR_SEPARATE_ATOMIC_PROMOTION",
                "champion_sha256": P, "candidate_sha256": C, "reasons": []}

    def test_missing_receipt_holds(self):
        with tempfile.TemporaryDirectory() as d:
            result = enforce_r2_ocean_admission(self.eligible(), {}, Path(d))
        self.assertEqual(result["decision"], "HOLD")
        self.assertIn("R2_OCEAN_ADMISSION_UNVERIFIED", result["reasons"])

    def test_self_asserted_pass_without_receipt_holds(self):
        with tempfile.TemporaryDirectory() as d:
            result = enforce_r2_ocean_admission(self.eligible(), {"ocean_admission": {"status": "PASS"}}, Path(d))
        self.assertEqual(result["decision"], "HOLD")

    def test_prior_hold_is_not_overridden(self):
        with tempfile.TemporaryDirectory() as d:
            prior = self.eligible()
            prior["decision"] = "HOLD"
            prior["reasons"] = ["MISSING_OR_INVALID_SURVIVE"]
            result = enforce_r2_ocean_admission(prior, {}, Path(d))
        self.assertEqual(result["reasons"], ["MISSING_OR_INVALID_SURVIVE"])

    def test_invalid_parent_binding_holds(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            receipt = {"kind": "ocean_admission", "parent_sha256": "c" * 64,
                       "candidate_sha256": C, "status": "PASS",
                       "training_authorized": True, "source_isolation_verified": True,
                       "independent_exam_exclusion_verified": True,
                       "admission_run_id": "1", "producer_run_id": "2",
                       "source_sha256": "d" * 64}
            receipt["sha256"] = digest(receipt)
            (Path(d) / "ocean-admission.json").write_text(json.dumps(receipt))
            result = enforce_r2_ocean_admission(self.eligible(), {}, Path(d))
        self.assertEqual(result["decision"], "HOLD")

if __name__ == "__main__":
    unittest.main()
