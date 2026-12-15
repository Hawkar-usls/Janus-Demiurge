import unittest
import torch
from janus_model.model import JanusTinyTransformer,JanusModelConfig
from janus_model.cognitive_innervation_r2 import NeuralReceptors,measure,page,seal

class Receptors(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model=JanusTinyTransformer(JanusModelConfig()).eval()
    def test_hook_coverage_and_cleanup(self):
        r=measure(self.model,[1,2,3],"a"*64)
        self.assertEqual(len(r["layers"]),6)
        self.assertTrue(all(x["rms"]>=0 for x in r["layers"]))
        self.assertFalse(self.model.token._forward_hooks)
    def test_no_weight_change(self):
        old={k:v.clone() for k,v in self.model.state_dict().items()}
        measure(self.model,[1,2,3],"a"*64)
        self.assertTrue(all(torch.equal(v,self.model.state_dict()[k]) for k,v in old.items()))
    def test_utf8_page_budget(self):
        ids,n=page("ROWAN","абв"*200,128)
        self.assertLessEqual(len(ids),128)
        self.assertEqual(n%2,0)
    def test_window_hold(self):
        with self.assertRaises(ValueError):measure(self.model,[1]*129,"a"*64)
    def test_instrumented_output_matches(self):
        x=torch.tensor([[1,2,3]])
        with torch.no_grad():
            a,_=self.model(x)
            with NeuralReceptors(self.model,"a"*64):
                b,_=self.model(x)
        torch.testing.assert_close(a,b)
