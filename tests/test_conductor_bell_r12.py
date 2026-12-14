import copy
import json
import re
import unittest
from pathlib import Path
from tools.conductor_bell_r12 import verify_cycle, witness, observe_cycle, STATE, ROOT, digest

class BellEvidence(unittest.TestCase):
    def setUp(self):
        self.receipt=json.loads(Path("demiurge/conductor/runs/demiurge-20261209T231424Z-2bfca65b.json").read_text())
        self.state={"schema":"janus.demiurge.conductor_state.v1","last_cycle_id":self.receipt["cycle_id"],"last_receipt_sha256":"611964efaa2fa4e7b30e78945e024a3a7ae616d8377d4b597ec5bf7671f420b9","last_source_sha":self.receipt["source_sha"],"authority_delta":0,"last_final_phase":"COMPLETE","last_terminal_reason":"JANUS_SELECTED_COMPLETE","last_dispatch_count":4}
        self.rows=self.receipt["child_runs"]
        self.topology={"root":{"repository":ROOT,"watched_by":["left","backup"]}}
    def read(self, endpoint):
        rid=int(endpoint.rsplit("/",1)[1])
        row=next(x for x in self.rows if x["run_id"]==rid)
        return {"id":rid,"path":".github/workflows/"+row["workflow"],"head_branch":"main",
                "head_sha":row["child_head_sha"],"event":"workflow_dispatch","status":"completed",
                "conclusion":"success","head_repository":{"full_name":ROOT}}
    def test_valid(self):
        report=witness(self.state,self.receipt,self.topology,self.read)
        self.assertEqual(report["evidence"]["status"],"VERIFIED_COMPLETED_CYCLE")
        self.assertFalse(report["wake_authorized"])
        self.assertEqual(report["peer_acknowledgments"],0)
    def test_tampered_receipt(self):
        r=copy.deepcopy(self.receipt);r["authority_delta"]=1
        with self.assertRaisesRegex(ValueError,"BELL_RECEIPT_HASH"):
            verify_cycle(self.state,r,self.read)
    def test_unrelated_run(self):
        def bad(endpoint):
            r=self.read(endpoint);r["head_sha"]="0"*40;return r
        with self.assertRaisesRegex(ValueError,"BELL_CHILD_READBACK"):
            verify_cycle(self.state,self.receipt,bad)
    def test_missing_metadata(self):
        with self.assertRaisesRegex(ValueError,"BELL_CHILD_READBACK"):
            verify_cycle(self.state,self.receipt,lambda _:None)
    def test_duplicate_witness(self):
        with self.assertRaisesRegex(ValueError,"BELL_WITNESS_TOPOLOGY"):
            witness(self.state,self.receipt,{"root":{"repository":ROOT,"watched_by":["a","a"]}},self.read)
    def test_false_handoff(self):
        r=copy.deepcopy(self.receipt);r["child_runs"][1]["sense_run_id"]=1
        s=dict(self.state,last_receipt_sha256=digest(r))
        with self.assertRaisesRegex(ValueError,"BELL_HANDOFF_MISMATCH"):
            verify_cycle(s,r,self.read)
    def test_stop(self):
        r=copy.deepcopy(self.receipt);r["final_phase"]="THINK"
        s=dict(self.state,last_receipt_sha256=digest(r))
        with self.assertRaisesRegex(ValueError,"BELL_NOT_COMPLETE"):
            verify_cycle(s,r,self.read)

    def test_real_stopped_cycle(self):
        receipt=json.loads(Path("demiurge/conductor/runs/demiurge-20261209T232328Z-9afd296d.json").read_text())
        state={"schema":"janus.demiurge.conductor_state.v1","last_cycle_id":receipt["cycle_id"],"last_receipt_sha256":"6981e23fb4b8175b329893adb854d44a6553deb434d41ec804f52a0ed61626ed","last_source_sha":receipt["source_sha"],"authority_delta":0,"last_final_phase":"SENSE","last_terminal_reason":receipt["terminal_reason"]}
        self.rows=receipt["child_runs"]
        def failed(endpoint):
            row=self.read(endpoint);row["conclusion"]="failure";return row
        result=witness(state,receipt,self.topology,failed)
        self.assertEqual(result["evidence"]["status"],"VERIFIED_CHILD_FAILURE")
        self.assertEqual(result["evidence"]["failed_run_id"],48430002400)
        self.assertFalse(result["wake_authorized"])
        self.assertEqual(result["signal"],"STOP_OBSERVED_REVIEW_REQUIRED")

class BellIncompleteHistory(unittest.TestCase):
    def test_partial_terminal_history_is_not_idle(self):
        from tools.conductor_bell_r1 import classify
        row = {"id": 1, "head_branch": "main", "created_at": "2026-12-14T00:00:00Z",
               "status": "completed", "conclusion": "success"}
        for count in (None, 11, True):
            with self.subTest(count=count):
                result = classify({"state": "RUN_HISTORY_OBSERVED",
                                   "total_count": count, "runs": [row]})
                self.assertEqual(result["state"], "HOLD_INCOMPLETE_RUN_HISTORY")
                self.assertFalse(result["history_complete"])

    def test_partial_failed_history_remains_hold(self):
        from tools.conductor_bell_r1 import classify
        row = {"id": 1, "head_branch": "main", "created_at": "2026-12-14T00:00:00Z",
               "status": "completed", "conclusion": "failure"}
        result = classify({"state": "RUN_HISTORY_OBSERVED", "total_count": 12, "runs": [row]})
        self.assertEqual(result["state"], "HOLD_INCOMPLETE_RUN_HISTORY")

    def test_observed_active_run_remains_no_wake(self):
        from tools.conductor_bell_r1 import classify
        row = {"id": 1, "head_branch": "main", "created_at": "2026-12-14T00:00:00Z",
               "status": "in_progress", "conclusion": None}
        result = classify({"state": "RUN_HISTORY_OBSERVED", "total_count": 12, "runs": [row]})
        self.assertEqual(result["state"], "ACTIVE_OBSERVED_NO_WAKE")

    def test_duplicate_and_malformed_history_is_unknown(self):
        from tools.conductor_bell_r1 import classify
        row = {"id": 1, "head_branch": "main", "created_at": "2026-12-14T00:00:00Z",
               "status": "completed", "conclusion": "success"}
        for rows in ([row, row], [row, None], [row, dict(row, id=2, created_at="invalid")],
                     [row, dict(row, id=2, head_branch=None)], [dict(row, id=0)]):
            with self.subTest(rows=rows):
                result = classify({"state": "RUN_HISTORY_OBSERVED",
                                   "total_count": len(rows), "runs": rows})
                self.assertEqual(result["state"], "HOLD_INVALID_RUN_HISTORY")
