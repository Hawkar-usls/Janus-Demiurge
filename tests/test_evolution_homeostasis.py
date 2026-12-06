import unittest
from janus_model.extensions import evolution_homeostasis as h
def obs(files,rows=None):return {"registry_head":"a"*40,"files":files,"rows":rows or {},"errors":[]}
class Homeostasis(unittest.TestCase):
 def test_content_not_name(self):
    self.assertIsNone(h.summarize({"description":"PASS"}))
    self.assertEqual(h.summarize({"status":"PASS__HOLD"})["lane"],"MIXED_REVIEW")
    self.assertFalse(h.summarize({"status":"PASS"})["activation_authority"])
 def test_bootstrap_not_arrival(self):
    s,d=h.advance(None,obs({"a":"b"*40}),10000)
    self.assertEqual(d["observed_changes"],0);self.assertIsNone(d["forecast_mae_seconds"])
 def test_new_and_idle(self):
    a,_=h.advance(None,obs({}),10000)
    b,d=h.advance(a,obs({"a":"b"*40,"b":"c"*40,"c":"d"*40}),11000)
    self.assertEqual(d["interval_seconds"],900)
    c,e=h.advance(b,obs(b["seen"]),12000);self.assertEqual(e["observed_changes"],0)
 def test_history_keeps_removed(self):
    r={"blob":"b"*40,**h.summarize({"status":"PASS"})}
    a,_=h.advance(None,obs({"a":r["blob"]},{"a":r}),10000)
    b,d=h.advance(a,obs({}),11000)
    self.assertEqual(d["historical_versions"],1);self.assertEqual(d["reported_positive_backlog"],0)
 def test_health_and_cooldown(self):
    p=h.seal({"schema":"janus.evolution.selective.active.v1","receipt":"b"*64})
    a,d=h.advance(None,obs({}),10000,p);self.assertTrue(d["health"]["request"])
    b,d=h.advance(a,obs({}),11000,p);self.assertFalse(d["health"]["request"])
    c,d=h.advance(b,obs({}),40000,p);self.assertTrue(d["health"]["request"])
 def test_corrupt(self):
    a,_=h.advance(None,obs({}),10000);a["at"]=0
    with self.assertRaises(ValueError):h.advance(a,obs({}),11000)
 def test_forecast_calibration(self):
    a,_=h.advance(None,obs({}),10000)
    b,d=h.advance(a,obs({"a":"b"*40}),14000)
    self.assertEqual(d["forecast_samples"],1);self.assertEqual(d["forecast_mae_seconds"],400)
 def test_invalid_active(self):
    a,d=h.advance(None,obs({}),10000,{"receipt":"x"})
    self.assertEqual(d["health"]["status"],"ACTIVE_POINTER_INVALID_HOLD")
if __name__=="__main__":unittest.main()
