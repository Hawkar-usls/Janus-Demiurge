"""Regression: the historical bridge must not invent candidate or exam proof."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tools import janus_generation_real_evidence_bridge_r1 as bridge

class TestRealEvidenceBridge(unittest.TestCase):
    def test_missing_entry_does_not_create_candidate_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            old = os.getcwd()
            try:
                os.chdir(directory)
                result = bridge.bridge()
                self.assertEqual(result["decision"], "HOLD")
                self.assertEqual(result["reasons"], ["INVALID_CANDIDATE_IDENTITY"])
                self.assertNotIn("candidate_sha256", result["candidate_evidence"])
                self.assertNotIn("independent_maat", result["candidate_evidence"])
            finally:
                os.chdir(old)

    def test_missing_proof_never_promotes(self):
        result = bridge.decide(
            {"generation":66, "champion_sha256":bridge.PARENT},
            {"generation":67, "parent_sha256":bridge.PARENT, "candidate_sha256":"b"*64},
        )
        self.assertEqual(result["decision"], "HOLD")
        self.assertFalse(result["production_authority"])
        self.assertTrue(any(x.startswith("MISSING_OR_INVALID_") for x in result["reasons"]))

if __name__ == "__main__":
    unittest.main()
