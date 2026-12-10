import unittest
import torch
from janus_model.model import JanusTinyTransformer,JanusModelConfig
from janus_model.cognitive_nervous_system_r4 import fixture,features,train,evaluate
class NervousSystem(unittest.TestCase):
    def test_route_structure(self):
        f=fixture(1,4096);cur=f["root"]
        for _ in range(2):
            options=f["graph"][cur]
            cur=next(o for o in options if f["labels"][o]==f["target"])
        self.assertEqual(cur,f["terminal"])
        self.assertGreater(len(f["graph"]),4096)
    def test_native_hook_cleanup(self):
        torch.set_num_threads(1)
        m=JanusTinyTransformer(JanusModelConfig()).eval()
        x,y,n=features(m,"Find red. A:red B:blue.")
        self.assertEqual(x.shape[0],128)
        self.assertEqual(y.shape[0],258)
        self.assertLessEqual(n,128)
        self.assertFalse(m.norm._forward_hooks)
    def test_isolated_training_and_control(self):
        torch.set_num_threads(1)
        m=JanusTinyTransformer(JanusModelConfig()).eval()
        prior={k:v.clone() for k,v in m.state_dict().items()}
        h,t=train(m,count=8)
        s,rows=evaluate(m,h,888,4,16)
        self.assertEqual(s["EXACT_MATCH"]["terminal_correct"],4)
        self.assertEqual(len(rows),16)
        self.assertTrue(all(torch.equal(v,m.state_dict()[k]) for k,v in prior.items()))
