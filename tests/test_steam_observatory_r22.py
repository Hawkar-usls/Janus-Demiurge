import unittest, datetime as dt, math
from tools.steam_observatory_r22 import rhythm,forecast,event_response,synthetic,report
from tools.steam_observatory_r21 import UTC
T=dt.datetime(2026,10,1,tzinfo=UTC)
def series(days=14,amp=.2):
    return {T+dt.timedelta(hours=h):round(50000*(1+amp*math.sin(h*math.pi/12))) for h in range(days*24)}
class Exam(unittest.TestCase):
    def test_flat(self):self.assertTrue(rhythm(series(14,0))["flat_candidate"])
    def test_cycle(self):self.assertFalse(rhythm(series())["flat_candidate"])
    def test_no_history(self):self.assertEqual(rhythm(series(2))["status"],"INSUFFICIENT_COMPLETE_DAYS")
    def test_forecast(self):
        r=forecast(series());self.assertEqual(r["same_hour_mae"],0);self.assertGreater(r["persistence_mae"],0)
    def test_short_forecast(self):self.assertEqual(forecast(series(3))["status"],"INSUFFICIENT_PAIRED_HISTORY")
    def test_missing_not_filled(self):
        s=series(7);del s[T];self.assertEqual(rhythm(s)["days"],6)
    def test_event(self):
        r=event_response(series(),(T+dt.timedelta(days=5)).isoformat());self.assertEqual(r["median_relative_change"],0);self.assertFalse(r["causal_attribution"])
    def test_event_missing(self):self.assertEqual(event_response(series(1),T.isoformat())["status"],"INSUFFICIENT_MATCHED_EVENT_HOURS")
    def test_synthetic(self):
        r=synthetic(6212026);self.assertEqual(r["results"]["flat_signature_detected"],30);self.assertEqual(r["results"]["cyclic_signature_not_detected"],30);self.assertFalse(r["bot_detection_calibrated"])
    def test_no_fraud_claim(self):self.assertEqual(report([])["verdict"],"ARTIFICIAL_CCU_ATTRIBUTION_UNDETERMINED")
