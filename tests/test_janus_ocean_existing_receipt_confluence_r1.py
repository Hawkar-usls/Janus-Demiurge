"""Synthetic unit fixtures only, never Ocean research evidence."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from tools.janus_ocean_existing_receipt_confluence_r1 import collect


class OceanConfluenceTests(unittest.TestCase):
    def test_preserves_source_hash_and_no_authority(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "source.json"
            raw = b'{"schema":"test","status":"HOLD","candidate_sha256":"abc"}'
            p.write_bytes(raw)
            result = collect([("native_anchor", str(p))])
            self.assertEqual(result["sources"][0]["bytes_sha256"],
                             hashlib.sha256(raw).hexdigest())
            self.assertEqual(result["sources"][0]["reported_status"], "HOLD")
            self.assertFalse(result["training_authorized"])
            self.assertFalse(result["promotion_authority"])
            self.assertFalse(result["independent_exam"])

    def test_independent_hold_statuses_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "independent.json"
            p.write_text(json.dumps({"schema": "independent", "survive_status": "HOLD",
                                     "maat_status": "HOLD", "candidate_sha256": "test"}))
            result = collect([("native_anchor", str(p))])
            witness = result["sources"][0]
            self.assertEqual(witness["reported_status"], "HOLD")
            self.assertEqual(witness["survive_status"], "HOLD")
            self.assertEqual(witness["maat_status"], "HOLD")

    def test_unknown_role_rejected(self):
        with self.assertRaisesRegex(ValueError, "UNKNOWN_ROLE"):
            collect([("unknown", "/missing")])

    def test_non_object_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text("[]")
            with self.assertRaisesRegex(ValueError, "RECEIPT_OBJECT"):
                collect([("survive", str(p))])


if __name__ == "__main__":
    unittest.main()
