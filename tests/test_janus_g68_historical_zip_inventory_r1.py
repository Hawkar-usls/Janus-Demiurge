"""Fail-closed tests for historical ZIP inventory; fixture data is not research evidence."""
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from tools.janus_g68_historical_zip_inventory_r1 import inspect, EXPECTED_CANDIDATE, EXPECTED_FOUNDER


class HistoricalZipInventoryTests(unittest.TestCase):
    def test_missing_files_holds(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "empty.zip"
            with zipfile.ZipFile(p, "w") as z:
                z.writestr("readme.txt", "test")
            r = inspect(p)
            self.assertEqual(r["status"], "HOLD")
            self.assertIn("REQUIRED_ARTIFACT_FILES_MISSING", r["reasons"])

    def test_mismatched_checkpoint_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sample.zip"
            with zipfile.ZipFile(p, "w") as z:
                z.writestr("candidate.pt", b"test-only")
                z.writestr("generation-receipt.json", json.dumps({
                    "candidate_sha256": EXPECTED_CANDIDATE,
                    "founder_sha256": EXPECTED_FOUNDER}))
                z.writestr("corpus/corpus_manifest.json", json.dumps({
                    "records": [], "source_commit": "test"}))
            r = inspect(p)
            self.assertEqual(r["status"], "HOLD")
            self.assertIn("CANDIDATE_BYTES_MISMATCH", r["reasons"])
            self.assertFalse(r["production_promotion"])
            self.assertIn("TRAINING_CORPUS_BYTES_NOT_ARCHIVED", r["reasons"])


if __name__ == "__main__":
    unittest.main()
