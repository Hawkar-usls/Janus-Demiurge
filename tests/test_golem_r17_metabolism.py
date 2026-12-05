import tempfile,unittest
from pathlib import Path
from tools.golem_r17_metabolism import *
from tools.scavenger_r21_atlas import QuotaLedger
class Exam(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.j,self.s,self.b=new_journal(self.root/"nimb.db")
        self.q=QuotaLedger(self.root/"quota.db");self.q.observe("nvidia/account",1,1,5,10,"a"*64,reviewed=True)
        self.r=dict(provider="nvidia",route="nvidia/fixture",owner_authorized=True,terms_reviewed=True,nonbillable_verified=True,utility_reviewed=True,training_rights_reviewed=True,paid_fallback=False,terms_until=5,terms_evidence="b"*64,utility=1,costs={"nvidia/account":1})
    def p(self,organ="TRINITY",repo="Hawkar-usls/Janus-Demiurge",now=2,**kw):
        return plan(organ,"reasoning",repo,[self.r],self.q,now,baseline_pass=kw.get("baseline",False),public_input=kw.get("public",True))
    def test_inventory(self):self.assertEqual(len(allocation()),16)
    def test_route(self):self.assertEqual(self.p()["status"],"SHADOW_PLAN");self.assertFalse(self.p()["execution_authority"])
    def test_role(self):self.assertEqual(self.p(organ="RETINA")["status"],"HIBERNATE_REVIEW")
    def test_repo(self):self.assertEqual(self.p(repo="other")["status"],"HIBERNATE_REVIEW")
    def test_private(self):self.assertEqual(self.p(public=False)["status"],"HOLD_PRIVATE")
    def test_baseline(self):self.assertEqual(self.p(baseline=True)["status"],"LOCAL_SUFFICIENT")
    def test_stale(self):self.assertEqual(self.p(now=5)["status"],"HIBERNATE_REVIEW")
    def test_paid(self):self.r["paid_fallback"]=True;self.assertEqual(self.p()["status"],"HIBERNATE_REVIEW")
    def test_terms(self):self.r["training_rights_reviewed"]=False;self.assertEqual(self.p()["status"],"HIBERNATE_REVIEW")
    def test_budget(self):
        self.q.reserve("first",self.r["costs"],2)
        self.assertEqual(self.p()["status"],"HIBERNATE_REVIEW")
        with self.assertRaises(RuntimeError):self.q.reserve("first",self.r["costs"],2)
    def test_consensus_wrong(self):
        self.assertIsNone(exchange(self.j,self.b,task("ru",2,3,"add"),"6","6"))
        self.assertEqual(sum(e["status"]=="FAILURE" for e in self.j.memory()["events"]),2)
    def test_retention_restore(self):
        t=task("en",2,3,"add");self.assertEqual(exchange(self.j,self.b,t,"5","5")["answer"],"5")
        before=self.j.memory();exchange(self.j,self.b,t,"5","5");self.assertEqual(before,self.j.memory())
        child=self.j.fork(0,self.j.state({"candidate":"test"}),self.b)
        self.j.restore(child,self.s,"rollback");self.assertEqual(Journal(self.root/"nimb.db").memory(),before)
    def test_regression(self):
        b={"items":{"a":True,"b":False},"anchor_nll":1.0}
        self.assertFalse(retention(b,{"items":{"a":False,"b":True},"anchor_nll":1.0})["research_gate"])
        self.assertFalse(retention(b,{"items":{"a":True,"b":True},"anchor_nll":1.1})["research_gate"])
        self.assertTrue(retention(b,{"items":{"a":True,"b":True},"anchor_nll":1.01})["research_gate"])
if __name__=="__main__":unittest.main()
