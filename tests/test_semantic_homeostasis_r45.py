import unittest
import torch
from janus_model.model import JanusTinyTransformer,JanusModelConfig
from janus_model.cognitive_virtual_memory_r42 import make_pages
from janus_model.semantic_homeostasis_r45 import decide,sample,heads,walk,semantic,validate_prefix
from janus_model.cognitive_state_continuity_r43 import envelope
from janus_model.cognitive_innervation_r2 import seal
def r(a,b,av=True,bv=True):return {"context":{"choice":a,"valid":av},"protected":{"choice":b,"valid":bv}}
class Homeostasis(unittest.TestCase):
    def test_fast_agree(self):self.assertEqual(decide(r(0,0)),(0,"AGREE"))
    def test_recovery(self):
        self.assertEqual(decide(r(0,1)),(None,"RETRY"))
        self.assertEqual(decide(r(0,1,False),r(0,1,False)),(1,"RECOVERED_PROTECTED"))
        self.assertEqual(decide(r(0,1),r(1,1)),(1,"RECOVERED_AGREE"))
    def test_double_fault_hold(self):self.assertEqual(decide(r(0,1,False,False),r(0,1,False,False)),(None,"HOLD"))
    def test_receptors(self):
        torch.set_num_threads(1);m=JanusTinyTransformer(JanusModelConfig()).eval()
        x,n=sample(m,0,make_pages(1,4)[0])
        self.assertEqual(set(x),{"context","protected"});self.assertEqual(x["protected"].numel(),256)
        self.assertLessEqual(n,128);self.assertFalse(m.token._forward_hooks);self.assertFalse(m.norm._forward_hooks)
    def test_semantic_numeric_separate(self):
        x={"page":0,"source":"a","before":0,"after":1,"decision":"AGREE","initial":1.}
        self.assertEqual(semantic([x]),semantic([{**x,"initial":1.00001}]))
        self.assertNotEqual(semantic([x]),semantic([{**x,"after":0}]))
    def test_prefix_wrong_parent(self):
        p=make_pages(2,4)
        row=envelope({"task":"t","pages_sha256":seal(p),"checkpoint":"bad","head":"h","prefix":{}})
        with self.assertRaises(ValueError):validate_prefix(row,"t",p,"ck","h")
