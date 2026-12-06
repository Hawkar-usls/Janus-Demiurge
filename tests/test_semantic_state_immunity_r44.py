import unittest
import torch
from janus_model.model import JanusTinyTransformer,JanusModelConfig
from janus_model.cognitive_virtual_memory_r42 import make_pages
from janus_model.semantic_state_immunity_r44 import receptor,vector,semantic_trace,anomalous,walk,head_for
class Immunity(unittest.TestCase):
    def test_semantic_trace_excludes_float_noise(self):
        a={"page":0,"input":0,"output":1,"decision":"PROVISIONAL","rms":1.0}
        self.assertEqual(semantic_trace([a]),semantic_trace([{**a,"rms":1.00001}]))
        self.assertNotEqual(semantic_trace([a]),semantic_trace([{**a,"output":0}]))
    def test_hidden_hook(self):
        torch.set_num_threads(1)
        m=JanusTinyTransformer(JanusModelConfig()).eval()
        v,n=receptor(m,0,make_pages(5,4)[0])
        self.assertEqual(tuple(v.shape),(3,128));self.assertEqual(vector(v).numel(),256)
        self.assertLessEqual(n,128);self.assertFalse(m.norm._forward_hooks)
    def test_fault_detection(self):
        self.assertTrue(anomalous(torch.zeros(8),[[.5,2.],[.5,4.]]))
    def test_branches_and_fault_hold(self):
        torch.set_num_threads(1)
        m=JanusTinyTransformer(JanusModelConfig()).eval();h=head_for(m).eval()
        r=walk(m,h,make_pages(6,4),{"limits":[[.1,10.],[.1,20.]],"threshold":.5},"BRANCH",fault=True)
        self.assertEqual(r["native_forward_calls"],8)
        self.assertGreaterEqual(r["anomaly_flags"],2);self.assertFalse(r["accepted"])
        self.assertTrue(all(abs(sum(x["branches"])-1)<1e-5 for x in r["rows"]))
