import unittest
from fractions import Fraction as F
from tools.flow_r25_exploration import explore
from tools.flow_r25_exam import environment,trial,HORIZON
from tools.flow_r2_flight import NAMES,feedback
def obs():
    return {p:dict(availability="OBSERVED",quota=8,unit_cost=1,free_confirmed=True,authorized=True,drained=True,in_flight=0) for p in NAMES}
class ExplorationTests(unittest.TestCase):
    def test_cold_start(self):
        d,r=explore(0,obs(),[],80,0,56,[],price=F(3,4))
        self.assertEqual(r["mode"],"CURIOSITY");self.assertEqual(d["size"],1)
        self.assertFalse(d["execution_permitted"])
    def test_cooldown(self):
        d,r=explore(0,obs(),[],80,0,56,[],price=F(3,4))
        h=feedback(d,0,"FAILED")
        d,r=explore(1,obs(),[h],80,1,56,[h["receipt_sha256"]],price=F(3,4))
        self.assertIsNone(d);self.assertEqual(r["mode"],"WAIT")
    def test_ledger(self):
        with self.assertRaises(ValueError):explore(4,obs(),[],80,1,56,[])
        with self.assertRaises(ValueError):explore(4,obs(),[],80,0,56,["invalid"])
    def test_barren(self):
        e,_=environment(42,"barren");v=trial(e,"r25",F(3,4))
        self.assertEqual(v["useful"],0);self.assertLessEqual(v["cost"],12)
        self.assertGreater(v["probe_cost"],0)
    def test_recovery(self):
        e,_=environment(42,"cold_start_good");v=trial(e,"r25",F(3,4))
        self.assertLessEqual(v["first_useful"],4);self.assertGreater(v["useful"],0)
        self.assertEqual(trial(e,"r24",F(3,4))["useful"],0)
    def test_blocked_stop(self):
        e,_=environment(42,"blocked");v=trial(e,"r25",F(3,4))
        self.assertEqual(v["cost"],0);self.assertEqual(v["modes"]["BLOCKED"],56)
        self.assertTrue(all(x["action"]=="STOP" for x in v["trace"][HORIZON:]))
        self.assertIsNone(explore(56,obs(),[],80,0,56,[],cancelled=True)[0])
    def test_replay(self):
        e,_=environment(42,"switch")
        self.assertEqual(trial(e,"r25",F(1,2)),trial(e,"r25",F(1,2)))
