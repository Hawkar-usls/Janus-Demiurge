import base64
import hashlib
import json
import unittest
from tools.conductor_r8_evidence_bridge import inspect, HOLD, SOURCE


def fixture():
    original = b'{"status":"failure","observations":[]}'
    receipt = {"schema": "janus.conductor.registry_receipt.v1",
               "source": {"repository": SOURCE, "run_id": "51603980952", "run_attempt": "1",
                          "artifact_name": "conductor-r2-organism-observation-51603980952"},
               "authority": "ARCHIVE_CANDIDATE_ONLY", "training_admission": HOLD,
               "independent_maat": False, "original_sha256": hashlib.sha256(original).hexdigest(),
               "original_size_bytes": len(original),
               "original_base64": base64.b64encode(original).decode()}
    return receipt


def check(r, **kw):
    return inspect(json.dumps(r).encode(), **kw)


class BridgeTests(unittest.TestCase):
    def test_valid_negative_receipt_remains_hold(self):
        result = check(fixture())
        self.assertTrue(result["source_integrity_verified"])
        self.assertEqual(result["r8_admission"], "HOLD")
        self.assertEqual(result["training_examples_created"], 0)
        self.assertFalse(result["independent_maat"])

    def test_tampered_original(self):
        r = fixture()
        r["original_base64"] = base64.b64encode(b'{"status":"success"}').decode()
        result = check(r)
        self.assertIn("ORIGINAL_INTEGRITY_INVALID", result["errors"])
        self.assertFalse(result["source_integrity_verified"])

    def test_duplicate_source(self):
        r = fixture()
        self.assertIn("DUPLICATE_RECEIPT", check(r, prior_receipts={("51603980952", "1")})["errors"])

    def test_duplicate_hash(self):
        r = fixture()
        self.assertIn("DUPLICATE_RECEIPT", check(r, prior_receipts={r["original_sha256"]})["errors"])

    def test_exam_overlap(self):
        r = fixture()
        self.assertIn("EXAM_EXACT_OVERLAP", check(r, sealed_source_hashes={r["original_sha256"]})["errors"])

    def test_semantic_isolation_not_assumed(self):
        self.assertIn("SEMANTIC_EXAM_ISOLATION_UNPROVEN", check(fixture())["errors"])

    def test_rejects_training_authority(self):
        r = fixture()
        r["training_admission"] = "PASS"
        self.assertIn("AUTHORITY_INVALID", check(r)["errors"])

    def test_rejects_fork_origin(self):
        r = fixture()
        r["source"]["repository"] = "other/repo"
        self.assertIn("SOURCE_IDENTITY_INVALID", check(r)["errors"])

    def test_rejects_invalid_json(self):
        self.assertEqual(inspect(b"not json")["r8_admission"], "HOLD")

    def test_rejects_corrupt_base64(self):
        r = fixture()
        r["original_base64"] = "???"
        self.assertIn("ORIGINAL_BYTES_INVALID", check(r)["errors"])


if __name__ == "__main__":
    unittest.main()
