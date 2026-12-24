import base64
import hashlib
import json
import unittest

from tools.conductor_registry_receipt import build


class ConductorRegistryReceiptTests(unittest.TestCase):
    def setUp(self):
        self.raw = b'{"repository":"Hawkar-usls/Janus-Demiurge","run_id":"42","run_attempt":"1","status":"FAIL"}\n'
        self.args = dict(source_repo="Hawkar-usls/Janus-Demiurge", run_id="42",
                         run_attempt="1", artifact_name="conductor-r2-organism-observation-42")

    def test_round_trip_exact_original_bytes_and_negative_outcome(self):
        receipt = build(self.raw, **self.args)
        restored = base64.b64decode(receipt["original_base64"], validate=True)
        self.assertEqual(restored, self.raw)
        self.assertEqual(hashlib.sha256(restored).hexdigest(), receipt["original_sha256"])
        self.assertEqual(json.loads(restored)["status"], "FAIL")
        self.assertEqual(receipt["training_admission"], "HOLD_PENDING_SOURCE_AND_EXAM_ISOLATION")
        self.assertFalse(receipt["independent_maat"])

    def test_missing_bytes_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "ORIGINAL_BYTES_MISSING"):
            build(b"", **self.args)

    def test_mismatched_identity_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "SOURCE_IDENTITY_MISMATCH"):
            build(self.raw, **{**self.args, "run_id": "43"})

    def test_non_json_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "INVALID_ORIGINAL_JSON"):
            build(b"not json", **self.args)


if __name__ == "__main__":
    unittest.main()
