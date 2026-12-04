import unittest,json
from tools.steam_ccu_audit_r162 import DATA,summarize,indistinguishable
class Exam(unittest.TestCase):
    def test_all_cases_abstain(self):
        games=json.loads(DATA.read_text())["games"]
        self.assertEqual(len(games),3)
        self.assertTrue(all(summarize(g)["verdict"]=="INSUFFICIENT_EVIDENCE_CCU_MANIPULATION" for g in games))
    def test_marvel_bot_reports_not_proof(self):
        g=json.loads(DATA.read_text())["games"][2]
        r=summarize(g);self.assertEqual(r["follow_up"],"INVESTIGATE_BOT_TO_STEAM_SESSION_LINK")
        self.assertEqual(r["drop_from_window_max_pct"],86.29)
    def test_silksong_decline(self):
        self.assertEqual(summarize(json.loads(DATA.read_text())["games"][1])["drop_from_window_max_pct"],96.73)
    def test_two_worlds_same_observation(self):
        r=indistinguishable(10000,3000)
        for k in ("hypothesis_a","hypothesis_b"):self.assertEqual(sum(r[k].values()),r["observed"])
        self.assertFalse(r["aggregate_identifies_fraction"])
    def test_invalid(self):
        with self.assertRaises(ValueError):indistinguishable(100,101)
