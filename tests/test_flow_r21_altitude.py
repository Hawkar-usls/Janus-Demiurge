import unittest
from tools.flow_r21_altitude import allowance,altitude
from tools.flow_r21_calibration import environment,trial,GROUPS,HORIZON,BUDGET
from tools.flow_r2_flight import NAMES
class AltitudeTests(unittest.TestCase):
    def test_reserve(self):
        self.assertEqual(allowance(27,56,80,0),40)
        self.assertEqual(allowance(41,56,80,0),60)
        self.assertEqual(allowance(55,56,80,0),80)
        self.assertEqual(allowance(0,56,80,1),0)
    def test_invalid(self):
        for args in ((56,56,80,0),(0,56,80,81),(False,56,80,0)):
            with self.assertRaises(ValueError):allowance(*args)
    def test_all_paced_groups(self):
        env=environment(2001,"late_lift")
        for g in GROUPS:
            r=trial(env,g);self.assertLessEqual(r["cost"],BUDGET)
            if g!="r2_unpaced":self.assertLessEqual(r["spent_before_lift"],40)
            self.assertTrue(all(x["action"]=="STOP" for x in r["trace"][HORIZON:]))
    def test_false_signals_do_not_enter_altitude(self):
        env=environment(2001,"false_signal")
        altered=[(o,u,{p:-v for p,v in s.items()}) for o,u,s in env]
        self.assertEqual(trial(env,"altitude"),trial(altered,"altitude"))
    def test_unknown_and_stop(self):
        o={p:dict(availability="UNKNOWN",quota=None,unit_cost=1,free_confirmed=True,authorized=True,drained=True,in_flight=0) for p in NAMES}
        self.assertIsNone(altitude(5,o,[],80,0,56))
        self.assertIsNone(altitude(56,o,[],80,0,56,cancelled=True))
    def test_repeat(self):
        e=environment(2020,"switch")
        self.assertEqual(trial(e,"altitude"),trial(e,"altitude"))
