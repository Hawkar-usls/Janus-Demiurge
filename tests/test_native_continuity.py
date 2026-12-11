import tempfile,unittest
from pathlib import Path
import random
import torch
from janus_model.model import JanusTinyTransformer,JanusModelConfig
from janus_model.extensions import native_continuity as c
class Continuity(unittest.TestCase):
 def setUp(self):
    torch.set_num_threads(1)
    torch.manual_seed(91);random.seed(91)
    self.model=JanusTinyTransformer(JanusModelConfig(d_model=16,n_heads=2,n_layers=1,context_length=32))
    self.opt=torch.optim.AdamW(self.model.parameters(),lr=.001)
    self.g=torch.Generator().manual_seed(92)
    x=torch.randint(0,258,(2,16),generator=self.g);_,loss=self.model(x,x);loss.backward();self.opt.step()
    self.trace=[{"step":1,"batch_sha256":c.batch_digest(x,x),"loss_hex":float(loss.item()).hex()}]
    self.ident={"steps":3,"fixture":True}
 def test_roundtrip(self):
    with tempfile.TemporaryDirectory() as t:
        r=c.save(t,self.ident,self.model,self.opt,self.g,self.trace)
        restored=JanusTinyTransformer(self.model.config);o=torch.optim.AdamW(restored.parameters(),lr=.001);g=torch.Generator()
        trace=c.restore(t,self.ident,r["manifest_sha256"],restored,o,g)
        self.assertEqual(trace,self.trace);self.assertTrue(all(torch.equal(v,restored.state_dict()[k]) for k,v in self.model.state_dict().items()))
 def test_optimizer_bound_to_wrong_model_refused(self):
    with tempfile.TemporaryDirectory() as t:
        r=c.save(t,self.ident,self.model,self.opt,self.g,self.trace)
        restored=JanusTinyTransformer(self.model.config)
        other=JanusTinyTransformer(self.model.config)
        o=torch.optim.AdamW(other.parameters(),lr=.001)
        g=torch.Generator()
        before={k:v.clone() for k,v in restored.state_dict().items()}
        with self.assertRaisesRegex(ValueError,"OPTIMIZER_BINDING"):
            c.restore(t,self.ident,r["manifest_sha256"],restored,o,g)
        self.assertTrue(all(torch.equal(v,restored.state_dict()[k]) for k,v in before.items()))
 def test_negative_second_moment_refused(self):
    with tempfile.TemporaryDirectory() as t:
        next(iter(self.opt.state.values()))["exp_avg_sq"].fill_(-1)
        r=c.save(t,self.ident,self.model,self.opt,self.g,self.trace)
        restored=JanusTinyTransformer(self.model.config)
        o=torch.optim.AdamW(restored.parameters(),lr=.001)
        g=torch.Generator()
        before={k:v.clone() for k,v in restored.state_dict().items()}
        with self.assertRaisesRegex(ValueError,"OPTIMIZER_SECOND_MOMENT"):
            c.restore(t,self.ident,r["manifest_sha256"],restored,o,g)
        self.assertTrue(all(torch.equal(v,restored.state_dict()[k]) for k,v in before.items()))
        self.assertFalse(o.state)
 def test_wrong_lineage(self):
    with tempfile.TemporaryDirectory() as t:
        r=c.save(t,self.ident,self.model,self.opt,self.g,self.trace)
        with self.assertRaisesRegex(ValueError,"IDENTITY"):c.read(t,{"steps":4},r["manifest_sha256"])
 def test_wrong_seal(self):
    with tempfile.TemporaryDirectory() as t:
        c.save(t,self.ident,self.model,self.opt,self.g,self.trace)
        with self.assertRaisesRegex(ValueError,"IDENTITY"):c.read(t,self.ident,"0"*64)
 def test_tamper(self):
    import json,base64
    with tempfile.TemporaryDirectory() as t:
        r=c.save(t,self.ident,self.model,self.opt,self.g,self.trace);f=Path(t)/"latest.json";w=json.loads(f.read_text());b=bytearray(base64.b64decode(w["payload"]));b[0]^=1;w["payload"]=base64.b64encode(b).decode();f.write_text(json.dumps(w))
        with self.assertRaisesRegex(ValueError,"PAYLOAD"):c.read(t,self.ident,r["manifest_sha256"])
if __name__=="__main__":unittest.main()
