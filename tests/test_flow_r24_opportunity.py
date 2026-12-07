import unittest
from fractions import Fraction as F
from tools.flow_r24_opportunity import opportunity,evidence
from tools.flow_r24_exam import trial,environment,GROUPS,HORIZON
from tools.flow_r2_flight import NAMES,feedback
def obs():
    return {p:dict(availability="OBSERVED",quota=8,unit_cost=1,free_confirmed=True,authorized=True,drained=True,in_flight=0) for p in NAMES}
def hist(p,good):
    return [feedback(dict(epoch=i,provider=p,size=4,cost=4),4 if good else 0,"FINALIZED" if good else "FAILED") for i in range(44,52)]
class OpportunityTests(unittest.TestCase):
    def test_wait_expensive(self):
        o=obs();p=NAMES[0]
        for k in NAMES:
            if k!=p:o[k]["authorized"]=False
        d,r=opportunity(52,o,hist(p,False),80,40,56,price=F(3,4))
        self.assertIsNone(d);self.assertEqual(r["mode"],"WAIT")
    def test_positive(self):
        o=obs();p=NAMES[0]
        for k in NAMES:
            if k!=p:o[k]["authorized"]=False
        d,r=opportunity(52,o,hist(p,True),80,40,56,price=F(1,4))
        self.assertIsNotNone(d);self.assertFalse(d["execution_permitted"])
        self.assertGreater(F(r["net_estimate"]),0)
    def test_denied(self):
        o=obs()
        for p in o:o[p]["free_confirmed"]=False
        self.assertIsNone(opportunity(52,o,[],80,40,56)[0])
        self.assertIsNone(opportunity(56,o,[],80,40,56,cancelled=True)[0])
    def test_unknown(self):
        o=obs()
        for p in o:o[p].update(availability="UNKNOWN",quota=None)
        self.assertIsNone(opportunity(52,o,[],80,40,56)[0])
    def test_price_validation(self):
        with self.assertRaises(ValueError):opportunity(52,obs(),[],80,40,56,price=F(-1))
    def test_paired_replay(self):
        e,_=environment(42,"terminal_lift")
        for g in GROUPS:
            a=trial(e,g,F(1,2));self.assertLessEqual(a["cost"],80)
            self.assertEqual(a["net"],a["useful"]-a["cost"]/2)
            self.assertTrue(all(x["action"]=="STOP" for x in a["trace"][HORIZON:]))
        self.assertEqual(trial(e,"r24",F(1,2)),trial([(o,u,{k:-v for k,v in s.items()}) for o,u,s in e],"r24",F(1,2)))
