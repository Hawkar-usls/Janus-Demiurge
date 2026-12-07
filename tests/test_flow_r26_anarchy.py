import unittest
from fractions import Fraction as F
from tools.flow_r26_anarchy import sense,curiosity,Snapshot
from tools.flow_r26_exam import environment,trial
from tools.flow_r2_flight import NAMES
class CouplingTests(unittest.TestCase):
    def test_flow_unknown_replay(self):
        s=Snapshot()
        for t,kind in enumerate(("FLOW","UNKNOWN","CRITICAL")):
            ev={p:dict(state=kind,verified=True,receipt=p) for p in NAMES}
            s,r,b=sense(s,t,ev);self.assertEqual(s.debt,0);self.assertEqual(b,[])
    def test_verified_crisis(self):
        e=environment(42,"crisis")
        a=trial(e,"r26",F(3,4));self.assertEqual(a["crisis_actions"],0);self.assertGreater(a["debt"],0)
    def test_cold_start_barren_blocked(self):
        for name in ("cold_start_good","barren","blocked"):
            a=trial(environment(42,name),"r26",F(3,4))
            if name=="cold_start_good":self.assertLessEqual(a["first_useful"],4)
            elif name=="barren":self.assertLessEqual(a["cost"],12);self.assertEqual(a["debt"],0)
            else:self.assertEqual(a["cost"],0)
    def test_false_alarm(self):
        a=trial(environment(42,"false_alarm"),"r26",F(3,4))
        self.assertEqual(a["debt"],0);self.assertEqual(a["false_blocks"],0)
    def test_cancel(self):
        self.assertIsNone(curiosity(56,{},[],80,0,56,[],cancelled=True)[0])
