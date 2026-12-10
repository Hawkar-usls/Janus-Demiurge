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
    def test_empty_report_is_unknown_not_zero_usage(self):
        with self.assertRaisesRegex(Hold,"BILLING_ROWS_UNKNOWN"):
            parse_usage({"user":"Hawkar-usls","timePeriod":{"year":2026,"month":12},
                         "usageItems":[]},2026,12)

    def test_usage_scope_and_paid_amount(self):
        def snapshot(month, gross, net):
            return parse_usage({"user":"Hawkar-usls","timePeriod":{"year":2026,"month":month},
                "usageItems":[{"product":"Copilot","sku":"Copilot AI Credits",
                              "unitType":"ai-credits","grossQuantity":gross,"netAmount":net}]},2026,month)
        before=snapshot(12,"10","0")
        after=snapshot(12,"12","0.01")
        r=reconcile_usage(before,after)
        self.assertEqual(r["status"],"HOLD_ACCOUNT_PAID_USAGE_OBSERVED")
        self.assertEqual(r["account_delta_net_usd"],"0.01")
        self.assertIsNone(r["actual_session_credits"])
        self.assertFalse(r["overage_block_verified"])
        self.assertIsNone(before["remaining_included_credits"])
        with self.assertRaisesRegex(Hold,"BILLING_ROLLBACK_OR_PERIOD_CHANGE"):
            reconcile_usage(snapshot(11,"10","0"),after)
        with self.assertRaisesRegex(Hold,"BILLING_SNAPSHOT_SCOPE"):
            reconcile_usage(dict(before,account="other"),after)
        with self.assertRaisesRegex(Hold,"BILLING_ROLLBACK_OR_PERIOD_CHANGE"):
            reconcile_usage(after,snapshot(12,"13","0"))

    def test_mixed_sku_accounting_and_documented_alias(self):
        def snapshot(ai, cloud, paid):
            return parse_usage({"user":"Hawkar-usls","timePeriod":{"year":2026,"month":12},
                "usageItems":[
                  {"product":"Copilot AI Credits","sku":"AI Credit","unitType":"ai-credits",
                   "grossQuantity":ai,"netAmount":"0"},
                  {"product":"Copilot","sku":"Copilot Cloud Agent","unitType":"credits",
                   "grossQuantity":cloud,"netAmount":paid}]},2026,12)
        a=snapshot("3","20","0")
        b=snapshot("5","30","0.02")
        self.assertIsNone(a["account_gross_credits"])
        self.assertIsNone(a["remaining_included_credits"])
        self.assertEqual(a["sku_usage"]["CLOUD_AGENT"]["gross_credits"],"20")
        r=reconcile_usage(a,b)
        self.assertEqual(r["sku_deltas"]["AI_CREDITS"]["delta_credits"],"2")
        self.assertEqual(r["sku_deltas"]["CLOUD_AGENT"]["delta_credits"],"10")
        self.assertIsNone(r["account_delta_credits"])
        self.assertEqual(r["status"],"HOLD_ACCOUNT_PAID_USAGE_OBSERVED")
        self.assertFalse(r["overage_block_verified"])
        with self.assertRaises(Hold):
            reconcile_usage(a,snapshot("2","40","0"))
        changed=dict(b,sku_usage={"AI_CREDITS":b["sku_usage"]["AI_CREDITS"]})
        self.assertEqual(reconcile_usage(a,changed)["status"],"UNKNOWN_BILLING")
        with self.assertRaises(Hold):
            reconcile_usage(a,dict(b,account_net_usd="0"))

    def test_readonly_usage_observation(self):
        from datetime import datetime, timezone
        from unittest.mock import Mock
        from tools.key_copilot_admission_r12a import observe_current_usage
        from tools.beacon_external_receiver import check
        now=datetime(2026,12,11,tzinfo=timezone.utc)
        env={"GITHUB_REPOSITORY":"Hawkar-usls/Janus-Demiurge",
             "GITHUB_REF":"refs/heads/main","GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"42",
             "KEY_BILLING_READ_TOKEN":"fixture"}
        report={"user":"Hawkar-usls","timePeriod":{"year":2026,"month":12},
                "usageItems":[{"product":"Copilot AI Credits","sku":"AI Credit",
                               "unitType":"ai-credits","grossQuantity":"12","netAmount":"0"}]}
        read=Mock(return_value=report)
        r=observe_current_usage(env=env,read=read,now=now)
        check(r)
        read.assert_called_once_with("fixture",2026,12)
        self.assertTrue(r["usage_observed"])
        self.assertFalse(r["paid_usage_observed"])
        self.assertIsNone(r["remaining_included_credits"])
        self.assertFalse(r["hard_zero_overage_verified"])
        self.assertFalse(r["execution_authority"])
        self.assertEqual(r["provider_calls"],0)
        self.assertNotIn("fixture",str(r))
        read.reset_mock()
        r=observe_current_usage(env=dict(env,GITHUB_REF="refs/pull/1/merge"),read=read,now=now)
        read.assert_not_called()
        self.assertEqual(r["reason"],"RUNTIME_SCOPE")
        r=observe_current_usage(env=dict(env,KEY_BILLING_READ_TOKEN=""),read=read,now=now)
        read.assert_not_called()
        self.assertEqual(r["reason"],"BILLING_READ_CREDENTIAL_UNAVAILABLE")
        read.side_effect=Hold("BILLING_HTTP_403")
        r=observe_current_usage(env=env,read=read,now=now)
        self.assertEqual(r["reason"],"BILLING_HTTP_403")
        self.assertFalse(r["execution_authority"])

    def test_hold(self):
        r=prepare();check(r)
        self.assertEqual(r["status"],"HOLD_BILLING_AND_ROWAN")
        self.assertIsNone(r["rowan_reservation_commit"])
        self.assertIsNone(r["actual_session_credits"])
        self.assertFalse(r["execution_authority"])
        self.assertEqual(r["provider_calls"],0)
        self.assertIsNone(r["remaining_included_credits"])
        self.assertIn("HARD_ZERO_OVERAGE_POLICY",r["missing_evidence"])
