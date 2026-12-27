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

    def test_existing_examiner_receipt_source_and_scope(self):
        from tools.janus_generation_controller_r1 import digest
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            d=root/"independent-readback"
            d.mkdir()
            training=root/"training.json"
            training.write_text("unit test only")
            child="b"*64
            run_id="123456"
            run={"id":int(run_id),"workflow_id":bridge.G67_EXAM_WORKFLOW_ID,
                 "head_branch":"main","repository":{"full_name":"Hawkar-usls/Janus-Demiurge"},
                 "head_repository":{"full_name":"Hawkar-usls/Janus-Demiurge"},
                 "status":"completed","conclusion":"success","event":"push","run_attempt":1}
            (d/"source-run.json").write_text(json.dumps(run))
            report={"source_run":bridge.G67_TRAINING_RUN,"exam_run":run_id,
                    "parent_checkpoint_sha256":bridge.PARENT,"candidate_checkpoint_sha256":child,
                    "producer_receipt_sha256":bridge.filehash(training),
                    "cold_restore":"PASS","protection_capsule_verified":True,
                    "production_authority":False,"candidate_continuity_manifest_sha256":"d"*64,
                    "rng_restoration_verified":{"python_rng":True,"torch_rng":True,"batch_rng":True}}
            report["sha256"]=digest(report)
            (d/"report.json").write_text(json.dumps(report))
            fields={"parent_sha256":bridge.PARENT,"candidate_sha256":child,
                    "producer_run_id":bridge.G67_TRAINING_RUN,"exam_run_id":run_id,
                    "readback_report_sha256":report["sha256"]}
            hereditary={**fields,"kind":"hereditary_state","status":"PASS",
                         "scope":"SEALED_CANDIDATE_CONTINUITY_STATE_RESTORE_ONLY",
                         "continuity_manifest_sha256":"d"*64,
                         **{k:True for k in ("weights_restored","adamw_restored","python_rng_restored",
                                            "torch_rng_restored","batch_rng_restored","survive_maps_restored")}}
            hereditary["sha256"]=digest(hereditary)
            (d/"hereditary_state.json").write_text(json.dumps(hereditary))
            survive={**fields,"kind":"survive","status":"HOLD",
                     "protected_skill_replay_complete":False,"production_authority":False}
            survive["sha256"]=digest(survive)
            (d/"survive.json").write_text(json.dumps(survive))
            def e():return {"generation":67,"parent_sha256":bridge.PARENT,"candidate_sha256":child}
            valid=bridge.attach_g67_independent_readback(e(),training,root,expected_parent=bridge.PARENT)
            self.assertEqual(valid["hereditary_state"],hereditary)
            self.assertEqual(valid["survive"],survive)
            self.assertEqual(bridge.decide({"generation":66,"champion_sha256":bridge.PARENT},valid)["decision"],"HOLD")
            survive["status"]="PASS"
            survive["sha256"]=digest({k:v for k,v in survive.items() if k!="sha256"})
            (d/"survive.json").write_text(json.dumps(survive))
            invalid=bridge.attach_g67_independent_readback(e(),training,root,expected_parent=bridge.PARENT)
            self.assertNotIn("survive",invalid)
            (d/"hereditary_state.json").write_text(json.dumps(hereditary)+r"\n")
            invalid=bridge.attach_g67_independent_readback(e(),training,root,expected_parent=bridge.PARENT)
            self.assertNotIn("hereditary_state",invalid)
            run["workflow_id"]=1
            (d/"source-run.json").write_text(json.dumps(run))
            self.assertEqual(bridge.attach_g67_independent_readback(e(),training,root,expected_parent=bridge.PARENT),e())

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
