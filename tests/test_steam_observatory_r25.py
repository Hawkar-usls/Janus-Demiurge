import unittest
from tools.steam_observatory_r25 import scenario,features,fit,predict,exam,attribution,N,HOURS
class Exam(unittest.TestCase):
    def test_equal_ccu(self):
        for k in ("organic_variable","artificial_stationary","organic_long_session","artificial_overlap"):
            self.assertEqual({len(a) for _,a in scenario(1,k)},{N})
    def test_reproducible(self):self.assertEqual(scenario(2,"organic_variable"),scenario(2,"organic_variable"))
    def test_ambiguity(self):self.assertEqual(features(scenario(3,"organic_variable")),features(scenario(3,"artificial_overlap")))
    def test_long_session(self):self.assertEqual(features(scenario(3,"organic_long_session")),features(scenario(3,"artificial_stationary")))
    def test_incomplete(self):
        rows=scenario(2,"organic_variable");del rows[20]
        with self.assertRaises(ValueError):features(rows)
    def test_no_ground_truth(self):self.assertEqual(attribution(),"HOLD_INDEPENDENT_EVIDENCE_REQUIRED")
    def test_fit_reject_overlap(self):
        f={"median_entrant_fraction":.1}
        with self.assertRaises(ValueError):fit([("LOW_TURNOVER",f),("VARIABLE_TURNOVER",f)])
    def test_stress(self):
        r=exam()
        self.assertEqual(r["test_n"],200)
        self.assertEqual(r["identical_observation_pairs"],50)
        self.assertEqual(r["test_groups"]["organic_long_session"]["naive_false_bot_claim"],50)
        self.assertEqual(r["test_groups"]["artificial_overlap"]["naive_missed_artificial"],50)
        self.assertIsNone(r["empirical_bot_accuracy"])
        self.assertFalse(r["private_owner_data_used"])
