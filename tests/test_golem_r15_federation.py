import unittest,tempfile
from pathlib import Path
from tools.golem_r15_federation import manifest,capability_plan,route_shadow,meter_receipt,read_meter
from tools.scavenger_r21_atlas import QuotaLedger
REPO="Hawkar-usls/Janus-Demiurge"
class FederationExam(unittest.TestCase):
    def test_inventory(self):
        d=manifest();self.assertEqual(len(d["providers"]),14);self.assertNotIn("groq",[p["id"] for p in d["providers"]])
    def test_secrets_never_returned(self):
        r=capability_plan("web_search",REPO,{"JANUS_GOLEM_TAVILY_TOKEN":"secret-example"})
        self.assertNotIn("secret-example",str(r));self.assertFalse(r["execution_authority"])
    def test_cross_repo(self):
        r=capability_plan("reasoning",REPO,{"JANUS_GOLEM_OPENROUTER_TOKEN":"example"})
        p=next(p for p in r["candidates"] if p["provider"]=="openrouter")
        self.assertEqual(p["credential_presence"],"REMOTE_REPO")
    def test_type_boundary(self):
        self.assertEqual([p["provider"] for p in capability_plan("training",REPO,{})["candidates"]],["modal"])
    def test_meter_tavily(self):
        self.assertEqual(meter_receipt("tavily",{"plan_usage":2,"plan_limit":1000,"paygo_usage":0})["remaining"],998)
    def test_meter_firecrawl(self):
        self.assertEqual(meter_receipt("firecrawl",{"data":{"remainingCredits":1000,"planCredits":1000}})["remaining"],1000)
    def test_bad_meter(self):
        with self.assertRaises(ValueError):meter_receipt("tavily",{"plan_usage":True,"plan_limit":1000,"paygo_usage":0})
    def test_absent_token(self):
        self.assertEqual(read_meter("tavily",{})["status"],"MISSING")
    def test_shadow_quota(self):
        with tempfile.TemporaryDirectory() as t:
            q=QuotaLedger(Path(t)/"q.db")
            q.observe("nvidia/account",2,10,20,30,"a"*64,reviewed=True)
            r=dict(provider="nvidia",route="nvidia/test",owner_authorized=True,terms_reviewed=True,nonbillable_verified=True,utility_reviewed=True,paid_fallback=False,terms_until=20,terms_evidence="c"*64,utility=.5,costs={"nvidia/account":1})
            args=dict(baseline_pass=False,public_input=True)
            self.assertEqual(route_shadow("reasoning",REPO,{},[r],q,11,**args)["status"],"HIBERNATE_REVIEW")
            self.assertFalse(route_shadow("reasoning",REPO,{"NVIDIA_API_KEY":"test"},[r],q,11,**args)["execution_authority"])
            self.assertEqual(route_shadow("reasoning",REPO,{"NVIDIA_API_KEY":"test"},[r],q,11,**args)["status"],"SHADOW_PLAN")
            self.assertEqual(route_shadow("training",REPO,{"NVIDIA_API_KEY":"test"},[r],q,11,**args)["status"],"HIBERNATE_REVIEW")
