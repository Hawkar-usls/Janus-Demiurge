import unittest
from tools.flow_r23_homeostasis import homeostasis,estimate
from tools.flow_r23_exam import trial,environment,GROUPS,HORIZON
from tools.flow_r2_flight import NAMES,feedback
def obs():
    return {p:dict(availability="OBSERVED",quota=8,unit_cost=1,free_confirmed=True,authorized=True,drained=True,in_flight=0) for p in NAMES}
def hist(epoch,p,good=True):
    return [feedback(dict(epoch=epoch-i,provider=p,size=4,cost=4),4 if good else 0,"FINALIZED" if good else "FAILED") for i in (3,2,1)]
class HomeostasisTests(unittest.TestCase):
    def test_terminal_release(self):
        o=obs();p=NAMES[0];h=hist(52,p)
        for k in NAMES:
            if k!=p:o[k]["authorized"]=False
        d,r=homeostasis(52,o,h,80,40,56)
        self.assertEqual(r["mode"],"TERMINAL");self.assertEqual(d["size"],8)
        self.assertFalse(d["execution_permitted"])
    def test_terminal_not_for_bad_feedback(self):
        o=obs();p=NAMES[0];h=hist(52,p,False)
        for k in NAMES:
            if k!=p:o[k]["authorized"]=False
        _,r=homeostasis(52,o,h,80,40,56)
        self.assertNotEqual(r["mode"],"TERMINAL")
    def test_cost_current(self):
        o=obs();p=NAMES[0];h=hist(52,p);a=estimate(52,p,o,h)[0]
        o[p]["unit_cost"]=2;self.assertEqual(estimate(52,p,o,h)[0],a/2)
    def test_denied(self):
        o=obs()
        for p in NAMES:o[p]["free_confirmed"]=False
        self.assertIsNone(homeostasis(52,o,[],80,40,56)[0])
        self.assertIsNone(homeostasis(56,o,[],80,40,56,cancelled=True)[0])
    def test_all_groups(self):
        e,p=environment(42,"terminal_lift")
        for g in GROUPS:
            a=trial(e,g,p);self.assertLessEqual(a["cost"],80)
            self.assertTrue(all(x["action"]=="STOP" for x in a["trace"][HORIZON:]))
    def test_replay_and_no_signal(self):
        e,p=environment(42,"false_signal")
        self.assertEqual(trial(e,"r23",p),trial([(o,u,{k:-v for k,v in s.items()}) for o,u,s in e],"r23",p))
