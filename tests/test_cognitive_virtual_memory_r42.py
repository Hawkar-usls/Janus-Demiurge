import tempfile
from pathlib import Path
import unittest
import torch
from janus_model.model import JanusTinyTransformer,JanusModelConfig,ByteTokenizer
from janus_model.cognitive_virtual_memory_r42 import pair_pages,truth,prompt,walk,head_for,write_state,read_state
from janus_model.cognitive_innervation_r2 import seal
class VirtualMemory(unittest.TestCase):
    def test_counterfactual_window(self):
        a,b=pair_pages(1,4)
        self.assertEqual(a[-1],b[-1])
        self.assertNotEqual(truth(a),truth(b))
        self.assertGreater(sum(len(x["data"]) for x in a),128)
        self.assertTrue(all(len(ByteTokenizer.encode(prompt(0,x),bos=True))<=128 for x in a))
    def test_exact_resume_and_chain(self):
        a,_=pair_pages(2,4)
        with tempfile.TemporaryDirectory() as d:
            r=walk(None,None,a,"EXACT","a"*64,"b"*64,"t",Path(d)/"state.json")
        self.assertEqual(r["answer"],truth(a))
        self.assertTrue(r["resumed"])
        for i,s in enumerate(r["steps"]):
            self.assertEqual(s["parent_sha256"],r["steps"][i-1]["sha256"] if i else None)
    def test_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"state.json";a,_=pair_pages(3,4)
            write_state(p,{"task":"t","checkpoint":"a","head_hash":"b","page_set_sha256":seal(a),"next":2,"state":1,"previous_step_sha256":"p"})
            with self.assertRaises(ValueError):read_state(p,"wrong","a","b",a,"p")
            p.write_text(p.read_text().replace('"state": 1','"state": 0'))
            with self.assertRaises(ValueError):read_state(p,"t","a","b",a,"p")
    def test_native_bounded(self):
        torch.set_num_threads(1)
        m=JanusTinyTransformer(JanusModelConfig()).eval();h=head_for(m).eval()
        a,_=pair_pages(5,4)
        r=walk(m,h,a,"LEARNED_STATE","a","b","t")
        self.assertEqual(r["forward_calls"],4)
        self.assertTrue(all(s["sensor"]["input_tokens"]<=128 for s in r["steps"]))
