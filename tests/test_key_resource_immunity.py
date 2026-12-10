import unittest
from tools.key_resource_immunity import policy,reconcile,request_plan,birth,scan_text,observation
from tools.beacon_external_receiver import check
class Tests(unittest.TestCase):
    def test_every_catalog_entry_can_plan_without_authority(self):
        p=policy()
        for i in set(p["members"])|set(p["historical_ids"]):
            r=request_plan(i,"reasoning","test")
            self.assertTrue(r["catalog_member"]);self.assertFalse(r["execution_authority"]);self.assertEqual(r["paid_budget"],0);check(r)
    def test_unknown_and_disappearance(self):
        r=reconcile(["new_member"])
        self.assertIn("member:new_member",r["new"]);self.assertTrue(r["missing"]);self.assertFalse(r["coverage_complete"])
        self.assertEqual(request_plan("module:UNSEEN","reasoning","test")["status"],"HOLD_UNKNOWN_COMPONENT")
    def test_agent_no_inheritance(self):
        for i in range(512):
            a=birth("module:SPAWNCH",str(i));check(a);self.assertFalse(a["provider_credentials_inherited"]);self.assertFalse(a["execution_authority"])
    def test_no_payload_or_urls(self):
        for c,t in [("reasoning","https://example.invalid"),("raw_key","test")]:
            with self.assertRaises(ValueError):request_plan("module:SPAWNCH",c,t)
    def test_static_not_proof(self):
        self.assertEqual(scan_text("x.py","import openai")["status"],"REVIEW_REQUIRED")
        self.assertEqual(scan_text("x.py","print(1)")["status"],"NO_STATIC_INDICATOR_IN_SCANNED_TEXT")
        self.assertNotIn("import openai",str(scan_text("x.py","import openai")))
    def test_beacon_tamper(self):
        r=observation(["gateway"],"a"*40);check(r);r["authority_delta"]=1
        with self.assertRaises(ValueError):check(r)
