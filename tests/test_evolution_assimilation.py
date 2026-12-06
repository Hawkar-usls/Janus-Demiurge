import unittest
from janus_model.extensions import evolution_assimilation as a
R="hawkar-usls/janus-demiurge"; H="a"*40
ORG={R:{"key":"orchestrator","repo":"Hawkar-usls/Janus-Demiurge"}}
REF={"repos":[R],"heads":[H]}
class TestAssimilation(unittest.TestCase):
 def test_refs(self):
    r=a.refs({"source":{"repository":"Hawkar-usls/Janus-Demiurge","pr":1,"run":"https://github.com/Hawkar-usls/Janus-Demiurge/actions/runs/2","head":H}})
    self.assertEqual(r["prs"],[(R,1)]);self.assertEqual(r["runs"],[(R,2)])
 def test_untrusted(self):
    r=a.refs({"source":{"pr":"https://evil.example/Hawkar-usls/a/pull/1","run":"https://github.com/Other/a/actions/runs/2"}})
    self.assertFalse(r["prs"] or r["runs"])
 def test_merge_not_runtime(self):
    r=a.classify({"lane":"REPORTED_SUCCESS_REVIEW"},REF,ORG,[{"status":"OBSERVED","merged":True,"base":"main","head":H}],[])
    self.assertEqual(r["status"],"CODE_MERGE_VERIFIED_RUNTIME_UNKNOWN");self.assertFalse(r["activation_authority"])
 def test_wrong_head(self):
    r=a.classify({"lane":"REPORTED_SUCCESS_REVIEW"},REF,ORG,[{"status":"OBSERVED","merged":True,"base":"main","head":"b"*40}],[])
    self.assertEqual(r["exact_merge_count"],0)
 def test_native_hold(self):
    self.assertEqual(a.classify({"lane":"MODEL_NATIVE_GATE_REQUIRED"},REF,ORG,[],[])["lane"],"NATIVE_ADMISSION")
 def test_unmerged(self):
    self.assertEqual(a.classify({"lane":"ENGINEERING_INTEGRATION_REVIEW"},REF,ORG,[{"status":"OBSERVED","merged":False,"head":H}],[])["status"],"UNMERGED_EXACT_HEAD")
 def test_allowlist(self):
    e=a.Evidence(ORG);self.assertEqual(e.get("unknown","pulls",1)["status"],"UNSUPPORTED_REFERENCE");self.assertEqual(e.calls,0)
 def test_run_not_runtime(self):
    r=a.classify({"lane":"REPORTED_SUCCESS_REVIEW"},REF,ORG,[],[{"status":"OBSERVED","head":H,"conclusion":"success"}])
    self.assertEqual(r["runtime_use"],"UNKNOWN");self.assertEqual(r["exact_successful_run_count"],1)
if __name__=="__main__":unittest.main()
