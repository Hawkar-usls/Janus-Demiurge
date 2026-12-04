import unittest,datetime as dt,math
from tools.steam_observatory_r24 import examine,cohort_overlap,event_mask,EVENT_START,EVENT_END,TARGET,H,UTC
T=dt.datetime(2026,11,1,tzinfo=UTC)
def series():return {T+i*H:round(50000*(1+.2*math.sin(i*math.pi/12))) for i in range(400)}
class Exam(unittest.TestCase):
    def test_event(self):
        self.assertTrue(event_mask(TARGET,EVENT_START));self.assertFalse(event_mask(440,EVENT_START));self.assertFalse(event_mask(TARGET,EVENT_END))
    def test_adaptive(self):
        r=examine(series(),440);self.assertGreater(r["all"]["n"],0);self.assertLess(r["all"]["adaptive_mae"],r["all"]["persistence_mae"]);self.assertFalse(r["future_labels_used"])
    def test_missing(self):self.assertEqual(examine({},440)["all"]["n"],0)
    def test_event_separate(self):
        r=examine(series(),TARGET);self.assertEqual(r["event_hours"],24);self.assertEqual(r["all"]["n"]-r["outside_event_window"]["n"],24)
    def test_overlap(self):
        a={str(i) for i in range(100)};b={str(i) for i in range(50,150)}
        r=cohort_overlap([(T,a),(T+H,b)],authorized=True,complete=True)
        self.assertEqual(r["median_jaccard"],.3333);self.assertEqual(r["median_entrant_fraction"],.5);self.assertEqual(r["bot_attribution"],"UNDETERMINED")
    def test_same_roster(self):
        a={str(i) for i in range(100)};r=cohort_overlap([(T,a),(T+H,a)],authorized=True,complete=True);self.assertEqual(r["median_jaccard"],1);self.assertEqual(r["bot_attribution"],"UNDETERMINED")
    def test_no_consent(self):self.assertEqual(cohort_overlap([],complete=True)["status"],"HOLD_UNVERIFIED_COHORT")
    def test_gap(self):
        a={str(i) for i in range(100)};self.assertEqual(cohort_overlap([(T,a),(T+2*H,a)],authorized=True,complete=True)["status"],"HOLD_NO_ADJACENT_SLOTS")
    def test_small(self):self.assertEqual(cohort_overlap([(T,{"a"}),(T+H,{"a"})],authorized=True,complete=True)["status"],"HOLD_SMALL_COHORT")
