import unittest
from tools.flow_r22_adaptive import envelope,reserve_policy,adaptive
from tools.flow_r22_exam import environment,trial,GROUPS,HORIZON,BUDGET
from tools.flow_r2_flight import NAMES,feedback
def observations():
    return {p:dict(availability="OBSERVED",quota=8,unit_cost=1,free_confirmed=True,authorized=True,drained=True,in_flight=0) for p in NAMES}
def history(values):
    return [feedback(dict(epoch=i,provider=NAMES[0],size=2,cost=2),v,"FINALIZED" if v else "FAILED") for i,v in enumerate(values)]
class AdaptiveAltitudeTests(unittest.TestCase):
    def test_profiles(self):
        o=observations()
        self.assertEqual(reserve_policy(12,56,80,0,history([0,0,0]),o)["profile"],"conserve")
        self.assertEqual(reserve_policy(12,56,80,0,history([2,2,2]),o)["profile"],"release")
        self.assertEqual(reserve_policy(12,56,80,0,history([2,2,2]),o,linear=True)["profile"],"neutral")
    def test_envelope(self):
        self.assertEqual(envelope(27,56,80),60)
        self.assertEqual(envelope(55,56,80),80)
        with self.assertRaises(ValueError):envelope(56,56,80)
    def test_unknown_stop(self):
        o=observations()
        for p in o:o[p].update(availability="UNKNOWN",quota=None)
        self.assertIsNone(adaptive(5,o,[],80,0,56)[0])
        self.assertIsNone(adaptive(56,o,[],80,0,56,cancelled=True)[0])
    def test_paid_denied(self):
        o=observations()
        for p in o:o[p]["free_confirmed"]=False
        self.assertIsNone(adaptive(12,o,[],80,0,56)[0])
    def test_all_controls(self):
        e,p=environment(42,"late_lift")
        for g in GROUPS:
            v=trial(e,g,p)
            self.assertLessEqual(v["cost"],BUDGET)
            self.assertTrue(all(x["action"]=="STOP" for x in v["trace"][HORIZON:]))
    def test_replay_signal_immunity(self):
        e,p=environment(71,"false_signal")
        a=trial(e,"r22_adaptive",p)
        self.assertEqual(a,trial([(o,u,{k:-v for k,v in s.items()}) for o,u,s in e],"r22_adaptive",p))
