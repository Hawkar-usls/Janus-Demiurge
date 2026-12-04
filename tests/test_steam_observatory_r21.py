import datetime as dt,unittest,math
from tools.steam_observatory_r21 import APPS,UTC,Hold,analyze,values,slot,observe,collect,achievement_changes
START=dt.datetime(2026,11,1,tzinfo=UTC)
def sample(t,vals,context=False):
    return {"schema":"steam.observatory.r21.hour.v1","slot":t.isoformat(),"rows":[{"appid":a,"ccu":{"status":"PASS","value":v,"observed_at":t.isoformat()}} for a,v in zip(APPS,vals)],"context_sample":context}
def fixture(days=15):
    return [sample(START+dt.timedelta(hours=h),[round(b*(1+.25*math.sin((h%24)*math.pi/12))) for b in (50000,5000,12000)]) for h in range(days*24)]
class Exam(unittest.TestCase):
    def test_regular_daily(self):
        r=analyze(fixture());self.assertEqual(r["candidate_apps"],[]);self.assertGreater(r["games"][str(APPS[0])]["daily"]["lag24_correlation"],.99)
    def test_single_spike(self):
        rows=fixture();rows[-1]["rows"][0]["ccu"]["value"]*=3;r=analyze(rows)
        self.assertEqual(r["candidate_apps"],[str(APPS[0])]);self.assertFalse(r["same_hour_same_direction"])
    def test_shared_spike(self):
        rows=fixture()
        for r in rows[-1]["rows"]:r["ccu"]["value"]*=3
        self.assertTrue(analyze(rows)["same_hour_same_direction"])
    def test_missing_not_zero(self):
        rows=fixture();rows[-1]["rows"][0]["ccu"]={"status":"HOLD"};r=analyze(rows)
        self.assertEqual(r["games"][str(APPS[0])]["sample_count"],359);self.assertEqual(r["games"][str(APPS[0])]["latest"]["status"],"INSUFFICIENT_HISTORY")
    def test_future_not_baseline(self):
        rows=fixture(2);self.assertEqual(analyze(rows)["games"][str(APPS[0])]["latest"]["status"],"INSUFFICIENT_HISTORY")
    def test_duplicate_hour(self):
        r=fixture(1)
        with self.assertRaises(Hold):values(r+[r[-1]])
    def test_late_hour_rejected(self):
        r=sample(START,[1,2,3]);r["rows"][0]["ccu"]["observed_at"]=(START+dt.timedelta(hours=1)).isoformat()
        self.assertEqual(values([r])[APPS[0]],{})
    def test_unknown_app(self):
        with self.assertRaises(Hold):observe(999,"ccu",lambda u: {})
    def test_invalid_achievement(self):
        with self.assertRaises(Hold):observe(APPS[0],"achievements",lambda u:{"achievementpercentages":{"achievements":[{"name":"x","percent":101}]}})
    def test_string_percentage(self):
        self.assertEqual(observe(APPS[0],"achievements",lambda u:{"achievementpercentages":{"achievements":[{"name":"x","percent":"4.123456"}]}}),{"x":4.123456})
    def test_achievement_delta(self):
        r=[sample(START,[1,2,3]),sample(START+dt.timedelta(days=1),[1,2,3])]
        for s,v in zip(r,[5,7]):s["rows"][0]["achievements"]={"status":"PASS","value":{"a":v},"observed_at":s["slot"]}
        self.assertEqual(achievement_changes(r,APPS[0])["largest_changes_pp"],[("a",2)])
    def test_news_context(self):
        r=fixture();r[-1]["rows"][0]["news"]={"status":"PASS","value":[{"id":"1","title":"Update","published_at":r[-1]["slot"]}]}
        self.assertEqual(len(analyze(r)["nearby_news_48h"][str(APPS[0])]),1)
    def test_no_bot_attribution(self):
        r=fixture();r[-1]["rows"][0]["ccu"]["value"]*=10
        self.assertEqual(analyze(r)["verdict"],"NO_BOT_ATTRIBUTION_FROM_AGGREGATES")
