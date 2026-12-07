import copy, unittest
from tools.flow_r2_flight import NAMES,GROUPS,plan,reserve_shadow,feedback
from tools.flow_r2_calibration import environment,trial
def obs():
    return {p:dict(availability="OBSERVED",quota=8,unit_cost=1,free_confirmed=True,authorized=True,drained=True,in_flight=0) for p in NAMES}
def ledger():
    return dict(schema="janus.rowan.resource.v1",paid_budget_microusd=0,remaining={p:8 for p in NAMES},reservations={})
class FlightTests(unittest.TestCase):
    def test_stop(self):
        self.assertIsNone(plan(0,obs(),[],8,cancelled=True))
        self.assertIsNone(plan(0,obs(),[],0))
    def test_unknown_and_paid(self):
        o=obs()
        for p in NAMES:o[p].update(availability="UNKNOWN",quota=None)
        self.assertIsNone(plan(0,o,[],8))
        o=obs()
        for p in NAMES:o[p]["free_confirmed"]=False
        self.assertIsNone(plan(0,o,[],8))
    def test_budget_and_cas_transition(self):
        o=obs();d=plan(0,o,[],1);self.assertEqual(d["cost"],1)
        s=ledger();out=reserve_shadow(s,d,"a",o,1)
        self.assertEqual(s["remaining"][d["provider"]],8)
        self.assertEqual(out["remaining"][d["provider"]],7)
        with self.assertRaises(ValueError):reserve_shadow(out,d,"a",o,1)
        o[d["provider"]]["free_confirmed"]=False
        with self.assertRaises(ValueError):reserve_shadow(s,d,"b",o,1)
    def test_tamper(self):
        d=plan(0,obs(),[],8);h=feedback(d,1,"FINALIZED")
        self.assertIsNotNone(plan(1,obs(),[h],8))
        h["useful"]=0
        with self.assertRaises(ValueError):plan(1,obs(),[h],8)
    def test_future(self):
        d=plan(0,obs(),[],8);h=feedback(d,1,"FINALIZED")
        with self.assertRaises(ValueError):plan(0,obs(),[h],8)
    def test_replay(self):
        e=environment(4,"switch")
        for g in GROUPS:
            a=trial(e,g);self.assertEqual(a,trial(e,g));self.assertLessEqual(a["cost"],80)
            self.assertEqual(len(a["trace"]),64)
            self.assertTrue(all(x["action"]=="STOP" for x in a["trace"][56:]))
