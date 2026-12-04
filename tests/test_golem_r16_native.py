import unittest,copy
from tools.golem_r16_native import dispatch,candidate_transfer,forecast,Hold,digest
class Ledger:
    def __init__(self):self.used=0
    def reserve(self,w):
        if self.used:raise Hold("QUOTA_EXHAUSTED_OR_REPLAY")
        self.used+=1;return "a"*40
class Exam(unittest.TestCase):
    def setUp(self):self.ledger=Ledger();self.calls=0
    def transport(self):
        self.calls+=1
        return {"appid":730,"players":123,"observed_at":"2026-12-05T00:00:00+00:00"}
    def call(self,**kw):
        args=dict(organ="BEETLE",task="steam_current_players",baseline_pass=False,public_input=True,worker="exam",ledger=self.ledger,transport=self.transport)
        args.update(kw);return dispatch(**args)
    def test_local(self):
        self.assertEqual(self.call(baseline_pass=True)["status"],"LOCAL_SUFFICIENT");self.assertEqual(self.ledger.used,0);self.assertEqual(self.calls,0)
    def test_private(self):
        self.assertEqual(self.call(public_input=False)["status"],"HOLD_PRIVATE");self.assertEqual(self.ledger.used,0)
    def test_route(self):
        self.assertEqual(self.call(organ="RUBICON")["status"],"HOLD_UNADMITTED_ROUTE");self.assertEqual(self.calls,0)
    def test_replay(self):
        r=self.call();self.assertEqual(r["status"],"PUBLIC_ORGAN_OBSERVATION_PASS");self.assertEqual(r["observation_sha256"],digest(r["observation"]))
        with self.assertRaises(Hold):self.call()
        self.assertEqual(self.calls,1)
    def test_failure_no_refund(self):
        with self.assertRaises(Hold):self.call(transport=lambda:{"appid":1})
        self.assertEqual(self.ledger.used,1)
        with self.assertRaises(Hold):self.call()
    def test_transfer(self):
        r=self.call();t=candidate_transfer(r);self.assertFalse(t["training_admission"]);self.assertEqual(t["source_sha256"],digest(r))
    def test_tamper(self):
        r=self.call();r["observation"]["players"]=999
        with self.assertRaises(Hold):candidate_transfer(r)
    def test_forecast_no_history(self):
        self.assertEqual(forecast([])["status"],"HOLD_INSUFFICIENT_HISTORY")
    def test_forecast_baseline(self):
        rows=[{"appid":730,"players":100+i,"observed_at":f"2026-12-05T{i:02}:00:00+00:00"} for i in range(8)]
        self.assertEqual(forecast(rows)["persistence_mae"],1)
        self.assertFalse(forecast(rows)["production_admission"])
