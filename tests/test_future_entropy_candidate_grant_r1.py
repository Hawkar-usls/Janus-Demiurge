import datetime as dt
import hashlib
import json
import unittest
from tools.future_entropy_candidate_grant_r1 import evaluate,CHAIN,GENESIS
def sealed():
    first=37000000
    rounds=[first+20*i for i in range(128)]
    p={"schema":"janus.ocean.open_future_009b.v1","lane":"OPEN-FUTURE-009B","phase":"EARLY_PRECOMMIT",
       "quicknet_hash":CHAIN,"quicknet_genesis_unix":GENESIS,"quicknet_period_seconds":3,
       "target_rounds":rounds,"first_release_unix":GENESIS+(first-1)*3,
       "last_release_unix":GENESIS+(rounds[-1]-1)*3,"future_results_seen":False,"postselection_allowed":False,"probability_1":[0.5]*128,"bits":["1"]*128,"frozen_checkpoint_sha256":"a"*64,"forecast_model":"HISTORIC_FROZEN_JANUS_TINY_TRANSFORMER_004_BORN_TRAINED_NOT_DRAND_TRAINED"}
    digest=hashlib.sha256(json.dumps(p,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    return {"payload":p,"sha256":digest}
EXAM={"status":"PASS_SOURCE_ONLY_OCEAN_HOLD","source_run_id":53195726212,"source_artifact_id":18423073541,
      "verified_rounds":[30000000,30000001,30000002],"bls_verified_by_pinned_client":True,"hawking101_excluded":True}
class TestGrant(unittest.TestCase):
    def test_valid_candidate_only(self):
        r=evaluate(EXAM,sealed(),"2027-01-01T00:00:00Z",1798761600)
        self.assertEqual(r["status"],"CANDIDATE_ONLY_GRANT")
        self.assertFalse(r["production_authorized"])
        self.assertFalse(r["inheritance_authorized"])
    def test_missing_source_exam(self):
        r=evaluate({},sealed(),"2027-01-01T00:00:00Z",1798761600)
        self.assertEqual(r["status"],"HOLD")
    def test_modified_rounds(self):
        p=sealed();p["payload"]["target_rounds"][0]+=1
        self.assertEqual(evaluate(EXAM,p,"2027-01-01T00:00:00Z",1798761600)["status"],"HOLD")
    def test_late_commit(self):
        self.assertEqual(evaluate(EXAM,sealed(),"2027-06-01T00:00:00Z",1798761600)["status"],"HOLD")
    def test_not_future(self):
        self.assertEqual(evaluate(EXAM,sealed(),"2027-01-01T00:00:00Z",1900000000)["status"],"HOLD")
if __name__=="__main__":unittest.main()
