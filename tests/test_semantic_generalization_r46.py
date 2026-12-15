import unittest
import torch
from janus_model.model import JanusTinyTransformer,JanusModelConfig
from janus_model.semantic_generalization_r46 import pages,render,receptors,DynamicHead,truth,walk
class Generalization(unittest.TestCase):
    def test_positions_vary(self):
        a=pages(1,8);spans=[tuple(render([0,0],p)[1]) for p in a]
        self.assertGreater(len(set(spans)),1)
        self.assertTrue(all(len(render([0,0],p)[0])<=128 for p in a))
    def test_exact_control(self):
        p=pages(2,8,True)
        self.assertEqual(walk(None,None,p,"EXACT")["state"],truth(p))
    def test_dynamic_receptor(self):
        torch.set_num_threads(1)
        m=JanusTinyTransformer(JanusModelConfig()).eval()
        ids=[render([0,1],p)[0] for p in pages(3,2)]
        x,mask=receptors(m,ids);h=DynamicHead(128)
        y,a=h(x,mask)
        self.assertEqual(tuple(y.shape),(2,2))
        self.assertTrue(torch.allclose(a.sum(-1),torch.ones(2,6)))
        self.assertFalse(m.token._forward_hooks)
        self.assertFalse(m.norm._forward_hooks)
    def test_counterfactual(self):
        a=pages(4,8);b=[{**p,"update":list(p["update"])} for p in a];b[0]["update"][0]^=1
        self.assertEqual(a[-1],b[-1]);self.assertNotEqual(truth(a),truth(b))
