import copy
import json
import re
import unittest
from pathlib import Path
from tools.conductor_bell_r12 import verify_cycle, witness, STATE, ROOT, digest

class BellEvidence(unittest.TestCase):
    def setUp(self):
        self.state=json.loads(Path(STATE).read_text())
        self.receipt=json.loads(Path("demiurge/conductor/runs",self.state["last_cycle_id"]+".json").read_text())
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
