"""R2 negative tests: source admission is mandatory for promotion eligibility."""
import tempfile
import unittest
from pathlib import Path
from tools.janus_generation_controller_r1 import digest, enforce_r2_ocean_admission, verify_r2_github_provenance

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


    def test_github_readback_checks_all_three_independent_runs(self):
        import re
        receipt = {"parent_sha256": P, "candidate_sha256": C,
                   "produced_checkpoint_sha256": C, "examined_checkpoint_sha256": C}
        for i, role in enumerate(("admission", "producer", "examiner"), 1):
            receipt[role + "_run_id"] = str(i)
            receipt[role + "_head_sha"] = str(i) * 40
            receipt[role + "_artifact_id"] = i * 10
            receipt[role + "_artifact_zip_sha256"] = str(i) * 64
        def fetch(url):
            m = re.search(r"/runs/(\\d+)(/artifacts)?$", url)
            i = int(m.group(1))
            if m.group(2):
                return {"artifacts": [{"id": i * 10, "expired": False,
                        "digest": "sha256:" + str(i) * 64,
                        "workflow_run": {"id": i}}]}
            return {"id": i, "conclusion": "success", "head_sha": str(i) * 40,
                    "run_attempt": 1, "head_repository": {
                    "full_name": "Hawkar-usls/Janus-Demiurge"}}
        self.assertTrue(verify_r2_github_provenance(receipt, P, C, fetch))
        receipt["examined_checkpoint_sha256"] = "f" * 64
        self.assertFalse(verify_r2_github_provenance(receipt, P, C, fetch))
        receipt["examined_checkpoint_sha256"] = C
        receipt["examiner_run_id"] = receipt["producer_run_id"]
        self.assertFalse(verify_r2_github_provenance(receipt, P, C, fetch))

if __name__ == "__main__":
    unittest.main()
