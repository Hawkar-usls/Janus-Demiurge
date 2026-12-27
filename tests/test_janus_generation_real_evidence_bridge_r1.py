"""Regression: the historical bridge must not invent candidate or exam proof."""
import os
import json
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
                result = bridge.bridge({"generation":66,"champion_sha256":bridge.PARENT})
                self.assertEqual(result["decision"], "HOLD")
                self.assertEqual(result["reasons"], ["INVALID_CANDIDATE_IDENTITY"])
                self.assertNotIn("candidate_sha256", result["candidate_evidence"])
                self.assertNotIn("independent_maat", result["candidate_evidence"])
            finally:
                os.chdir(old)

    def test_historical_candidate_cannot_be_replayed_after_parent_advance(self):
        result=bridge.bridge({"generation":67,"champion_sha256":"b"*64})
        self.assertEqual(result["decision"],"HOLD")
        self.assertEqual(result["reasons"],["MISSING_PARENT_BOUND_CANDIDATE"])
        self.assertEqual(result["reason"],"HISTORICAL_PARENT_NO_LONGER_CANONICAL")
        self.assertFalse(result["production_authority"])
        self.assertNotIn("candidate_sha256",result["candidate_evidence"])

    def test_missing_proof_never_promotes(self):
        result = bridge.decide(
            {"generation":66, "champion_sha256":bridge.PARENT},
            {"generation":67, "parent_sha256":bridge.PARENT, "candidate_sha256":"b"*64},
        )
        self.assertEqual(result["decision"], "HOLD")
        self.assertFalse(result["production_authority"])
        self.assertTrue(any(x.startswith("MISSING_OR_INVALID_") for x in result["reasons"]))

    def test_adapter_rejects_unbound_and_unverified_receipts(self):
        from tools.janus_generation_controller_r1 import digest
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "receipts").mkdir()
            evidence = {"generation":67,"parent_sha256":bridge.PARENT,"candidate_sha256":"b"*64}
            receipt = {"kind":"hereditary_state","parent_sha256":bridge.PARENT,
                       "candidate_sha256":"c"*64,"status":"PASS"}
            receipt["sha256"] = digest(receipt)
            (root/"receipts"/"hereditary_state.json").write_text(json.dumps(receipt))
            bridge.attach_verified_receipts(evidence,root,expected_parent=bridge.PARENT)
            self.assertNotIn("hereditary_state",evidence)
            receipt["candidate_sha256"]="b"*64
            # Old digest is invalid, and must still fail closed.
            (root/"receipts"/"hereditary_state.json").write_text(json.dumps(receipt))
            bridge.attach_verified_receipts(evidence,root,expected_parent=bridge.PARENT)
            self.assertNotIn("hereditary_state",evidence)
            receipt["sha256"]=digest({k:v for k,v in receipt.items() if k!="sha256"})
            (root/"receipts"/"hereditary_state.json").write_text(json.dumps(receipt))
            bridge.attach_verified_receipts(evidence,root,expected_parent=bridge.PARENT)
            self.assertEqual(evidence["hereditary_state"],receipt)
            self.assertEqual(bridge.decide(
                {"generation":66,"champion_sha256":bridge.PARENT},evidence
            )["decision"],"HOLD")

    def test_new_lineage_parent_binding_and_stale_parent_rejection(self):
        from tools.janus_generation_controller_r1 import digest
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"receipts").mkdir()
            new_parent="d"*64
            candidate="e"*64
            evidence={"generation":69,"parent_sha256":new_parent,"candidate_sha256":candidate}
            receipt={"kind":"hereditary_state","parent_sha256":new_parent,
                     "candidate_sha256":candidate,"status":"HOLD"}
            receipt["sha256"]=digest(receipt)
            (root/"receipts"/"hereditary_state.json").write_text(json.dumps(receipt))
            bridge.attach_verified_receipts(evidence,root,expected_parent=bridge.PARENT)
            self.assertNotIn("hereditary_state",evidence)
            bridge.attach_verified_receipts(evidence,root,expected_parent=new_parent)
            self.assertEqual(evidence["hereditary_state"],receipt)
            self.assertEqual(bridge.decide(
                {"generation":68,"champion_sha256":new_parent},evidence
            )["decision"],"HOLD")
            evidence.pop("hereditary_state")
            receipt["parent_sha256"]=bridge.PARENT
            receipt["sha256"]=digest({k:v for k,v in receipt.items() if k!="sha256"})
            (root/"receipts"/"hereditary_state.json").write_text(json.dumps(receipt))
            bridge.attach_verified_receipts(evidence,root,expected_parent=new_parent)
            self.assertNotIn("hereditary_state",evidence)

    def test_independent_receipts_require_distinct_runs(self):
        from tools.janus_generation_controller_r1 import digest
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"receipts").mkdir()
            evidence={"generation":67,"parent_sha256":bridge.PARENT,"candidate_sha256":"b"*64}
            receipt={"kind":"independent_maat","parent_sha256":bridge.PARENT,
                     "candidate_sha256":"b"*64,"status":"PASS",
                     "producer_run_id":"123","exam_run_id":"123"}
            receipt["sha256"]=digest(receipt)
            (root/"receipts"/"independent_maat.json").write_text(json.dumps(receipt))
            bridge.attach_verified_receipts(evidence,root,expected_parent=bridge.PARENT)
            self.assertNotIn("independent_maat",evidence)

if __name__ == "__main__":
    unittest.main()
