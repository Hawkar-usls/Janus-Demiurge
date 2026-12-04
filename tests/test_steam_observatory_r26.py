import unittest,math
from tools.steam_observatory_r26 import entropy,summarize,compare,fixture,exam,classify,fit
class Exam(unittest.TestCase):
    def test_entropy(self):
        self.assertAlmostEqual(entropy([25,25,25,25]),1)
        self.assertEqual(entropy([100,0,0,0]),0)
        self.assertIsNone(entropy([0,0,0,0]))
    def test_missing(self):
        s=summarize(fixture(1,"missing"))
        self.assertIsNone(s["axes"]["session_length"]["entropy"])
        self.assertEqual(classify(fit(),s),"HOLD_MISSING")
    def test_low_coverage(self):
        p=fixture(2,"diverse");p["axes"]["account_age"]["counts"]=[1,1,1,1]
        self.assertEqual(summarize(p)["axes"]["account_age"]["status"],"LOW_COVERAGE")
    def test_overcount(self):
        p=fixture(2,"diverse");p["axes"]["account_age"]["counts"]=[100]*4
        with self.assertRaises(ValueError):summarize(p)
    def test_negative(self):
        p=fixture(2,"diverse");p["axes"]["account_age"]["counts"]=[-1,1,1,1]
        with self.assertRaises(ValueError):summarize(p)
    def test_consent(self):
        p=fixture(1,"diverse");p["authorized"]=False
        with self.assertRaises(ValueError):summarize(p)
    def test_identifier_rejected(self):
        p=fixture(1,"diverse");p["player_ids"]=["synthetic"]
        with self.assertRaises(ValueError):summarize(p)
    def test_compare(self):
        a=summarize(fixture(1,"diverse"))
        self.assertEqual(compare(a,a)["mean_absolute_entropy_distance"],0)
        self.assertEqual(compare(a,summarize(fixture(1,"missing")))["status"],"HOLD_INCOMPLETE_COMPARISON")
    def test_no_attribution(self):
        self.assertFalse(summarize(fixture(1,"concentrated"))["eligible_for_attribution"])
    def test_exam(self):
        r=exam();self.assertEqual(r["test_cohorts"],240)
        self.assertEqual(r["signature_results"]["missing"],{"HOLD_MISSING":60})
        self.assertIsNone(r["real_bot_accuracy"])
