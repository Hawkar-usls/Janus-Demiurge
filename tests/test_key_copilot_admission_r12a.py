import unittest
from tools.key_smartkeyring import SmartKeyring,ModelNavigator,Hold
from tools.key_copilot_admission_r12a import parse_usage,reconcile_usage,prepare
from tools.beacon_external_receiver import check
class Tests(unittest.TestCase):
    def test_route(self):
        r=[x for x in ModelNavigator().plan("code") if x["provider"]=="github_copilot"]
        self.assertEqual(r,[{"provider":"github_copilot","status":"HOLD_COPILOT_BILLING_ROWAN","execution_authority":False}])
    def test_ring(self):
        r=SmartKeyring([("GITHUB_TOKEN","github_copilot","ghs_FIXTURE_ONLY")])
        self.assertEqual(r.get_best_key("github_copilot").alias,"GITHUB_TOKEN")
        self.assertNotIn("FIXTURE",repr(r.inventory()))
        with self.assertRaises(Hold):SmartKeyring([("OTHER","github_copilot","ghs_FIXTURE")])
        with self.assertRaises(Hold):SmartKeyring([("GITHUB_TOKEN","github_copilot","sk-or-v1-TEST")])
    def test_usage(self):
        def make(n):return {"user":"Hawkar-usls","timePeriod":{"year":2026,"month":12},"usageItems":[{"product":"Copilot","sku":"Copilot AI Credits","unitType":"ai-credits","grossQuantity":n,"netAmount":0}]}
        before,after=[parse_usage(make(n),2026,12) for n in ("100.2","102.7")]
        r=reconcile_usage(before,after)
        self.assertEqual(r["account_delta_credits"],"2.5")
        self.assertIsNone(r["actual_session_credits"])
        with self.assertRaises(Hold):reconcile_usage(after,before)
        with self.assertRaises(Hold):parse_usage(make("NaN"),2026,12)
        with self.assertRaises(Hold):parse_usage(make(1),2026,11)
        self.assertEqual(reconcile_usage(None,None)["status"],"UNKNOWN_BILLING")
    def test_provider_schema(self):
        sample={"user":"Hawkar-usls","timePeriod":{"year":2026,"month":12},"usageItems":[{"product":"Copilot","sku":"Copilot AI Credits","unitType":"ai-credits","grossQuantity":"1.23456","netAmount":0,"discountQuantity":"1.23456"}]}
        self.assertEqual(parse_usage(sample,2026,12)["account_gross_credits"],"1.23456")
        sample["usageItems"][0]["sku"]="Other"
        with self.assertRaises(Hold):parse_usage(sample,2026,12)
    def test_hold(self):
        r=prepare();check(r)
        self.assertEqual(r["status"],"HOLD_BILLING_AND_ROWAN")
        self.assertIsNone(r["rowan_reservation_commit"])
        self.assertIsNone(r["actual_session_credits"])
        self.assertFalse(r["execution_authority"])
        self.assertEqual(r["provider_calls"],0)
