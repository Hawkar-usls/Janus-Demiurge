import unittest
import torch
from janus_model.model import JanusModelConfig, JanusTinyTransformer
from janus_model.context_evolution_r1 import expand, next_context

class ContextEvolutionTests(unittest.TestCase):
    def test_exact_ancestry_and_short_logits(self):
        base=JanusTinyTransformer(JanusModelConfig()).eval()
        for _ in range(2):
            candidate=expand(base).eval()
            self.assertEqual(candidate.config.context_length, base.config.context_length*2)
            for k,v in base.state_dict().items():
                other=candidate.state_dict()[k]
                self.assertNotEqual(v.data_ptr(),other.data_ptr())
                self.assertTrue(torch.equal(v,other[:v.shape[0]] if k=="pos.weight" else other))
            x=torch.randint(0,258,(1,32))
            with torch.no_grad():
                a,_=base(x); b,_=candidate(x)
                long,_=candidate(torch.randint(0,258,(1,candidate.config.context_length)))
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
            self.assertEqual(long.shape[1],candidate.config.context_length)
            self.assertTrue(torch.isfinite(long).all())
            base=candidate
    def test_resource_bound(self):
        self.assertEqual(next_context(4096),8192)
        with self.assertRaises(ValueError):
            next_context(8192)
