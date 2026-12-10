import unittest,os
from unittest.mock import patch
from tools.key_smartkeyring import SmartKeyring,ModelNavigator,identify,dispatch_cinema,Hold
class Tests(unittest.TestCase):
    def test_types(self):
        for x,p in [("AIzaTEST","gemini"),("gsk_TEST","groq"),("sk-or-v1-TEST","openrouter"),("sk-ant-TEST","anthropic"),("sk-TEST","AMBIGUOUS"),("a"*40,"UNKNOWN")]:self.assertEqual(identify(x),p)
    def test_wrong_type(self):
        with self.assertRaises(Hold):SmartKeyring([("K","gemini","gsk_TEST")])
    def test_rotation(self):
        r=SmartKeyring([("A","gemini","AIzaTEST1"),("B","gemini","AIzaTEST2")]);a=r.get_best_key("gemini");b=r.get_best_key("gemini")
        self.assertNotEqual(a.alias,b.alias);r.bury(a.alias);self.assertEqual(r.get_best_key("gemini").alias,b.alias)
        self.assertNotIn("AIza",repr(r.inventory()));self.assertNotIn("AIza",repr(a))
    def test_no_unknown_authority(self):
        self.assertTrue(all(not x["execution_authority"] for x in ModelNavigator().plan("reasoning")))
    def attempt(self,*,free=True,fail_at=0,paid=0,run="123"):
        rec={"utc_day":"2026-12-10","run_id":run,"paid_budget":paid,"provider_calls":0,"film_id":1}
        events=[]
        def bill(*a):events.append("bill");return {"billing_enabled":not free,"account_linked":False}
        def reserve(*a):
            events.append("reserve")
            if fail_at==events.count("reserve"):raise Hold("CAS")
            return "a"*40
        def gen(*a):events.append("generate");return {"draft":True}
        with patch.dict(os.environ,{"GITHUB_REPOSITORY":"Hawkar-usls/Janus-Demiurge","GITHUB_REF":"refs/heads/main","GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123"}):
            try:r=dispatch_cinema(rec=rec,row={"id":1},sentences=["public"],slot="cinema-gemini-day-2026-12-10-1",token="fixture",key="AIzaTEST",oauth="fixture",billing=bill,generate=gen,reserve=reserve)
            except Hold:r=None
        return r,events,rec
    def test_order(self):
        r,e,rec=self.attempt();self.assertEqual(e,["bill","reserve","reserve","generate"]);self.assertEqual(rec["provider_calls"],1);self.assertEqual(rec["key_broker"],"SMARTKEYRING_R1")
    def test_paid(self):
        self.assertEqual(self.attempt(free=False)[1],["bill"]);self.assertEqual(self.attempt(paid=1)[1],[])
    def test_reservation_failure(self):
        for i in (1,2):self.assertNotIn("generate",self.attempt(fail_at=i)[1])
    def test_run_binding(self):
        self.assertEqual(self.attempt(run="456")[1],[])
