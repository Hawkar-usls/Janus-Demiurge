import unittest
import random
import torch
from janus_model.model import JanusTinyTransformer,JanusModelConfig
from janus_model.context_homeostasis_r11 import plan,pair,expand,retrieval,gate
from janus_model.competency_baseline import TASKS

class Homeostasis(unittest.TestCase):
    def test_low_pressure(self):
        self.assertEqual(plan(128,.1,False)["status"],"HOLD_LOW_DEMAND")
    def test_adapt_after_hold(self):
        self.assertEqual(plan(128,.8,True)["target"],192)
        self.assertEqual(plan(128,.8,False)["target"],256)
    def test_resource(self):
        self.assertEqual(plan(1024,1,False)["status"],"HOLD_CPU_PROFILE_REVIEW")
    def test_counterfactual(self):
        x,y=pair(128,192,random.Random(1))
        self.assertTrue(torch.equal(x[0,-128:],x[1,-128:]))
        self.assertEqual(y.tolist(),[48,49])
        base=JanusTinyTransformer(JanusModelConfig()).eval()
        r=retrieval(base,128,192,5,count=2)
        self.assertEqual(r["paired_full_vocab_correct"],0)
    def test_inherit(self):
        base=JanusTinyTransformer(JanusModelConfig()).eval()
        c=expand(base,192).eval()
        self.assertTrue(torch.equal(base.pos.weight,c.pos.weight[:128]))
        self.assertNotEqual(base.pos.weight.data_ptr(),c.pos.weight.data_ptr())
        x=torch.randint(0,258,(1,32))
        with torch.no_grad():
            torch.testing.assert_close(base(x)[0],c(x)[0])
    def test_gate_fails_regression_and_weak_exam(self):
        m={"short_replay_delta_nll":0.,"candidate_full_nll":1.,"incumbent_tail_nll":2.,"candidate_tail_nll":2.}
        c=[{"task":t[0],"exact":True} for t in TASKS]
        e={"pairs":64,"paired_full_vocab_correct":64}
        self.assertTrue(gate(m,e,c,c,True))
        self.assertFalse(gate(m,{**e,"paired_full_vocab_correct":0},c,c,True))
        self.assertFalse(gate({**m,"short_replay_delta_nll":.1},e,c,c,True))
        self.assertFalse(gate(m,e,c,[{**a,"exact":False} for a in c],True))
