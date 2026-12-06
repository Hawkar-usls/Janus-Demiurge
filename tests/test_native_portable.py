import tempfile,unittest
from pathlib import Path
import torch
from janus_model.model import JanusTinyTransformer,JanusModelConfig
from janus_model.extensions import native_portable as p
class Portable(unittest.TestCase):
 def setUp(self):
    torch.set_num_threads(1);self.model=JanusTinyTransformer(JanusModelConfig(d_model=16,n_heads=2,n_layers=1,context_length=32));self.model.eval()
 def test_roundtrip(self):
    with tempfile.TemporaryDirectory() as t:
        new,r=p.roundtrip(self.model,"a"*64,Path(t));self.assertEqual(r["exact_tensors"],r["tensor_count"]);self.assertEqual(r["exact_logit_probes"],4)
 def test_tamper(self):
    m,b=p.export_native(self.model,"a"*64)
    with self.assertRaises(ValueError):p.restore_native(m,b[:-1]+bytes([b[-1]^1]),"a"*64,m["sha256"])
 def test_identity(self):
    m,b=p.export_native(self.model,"a"*64)
    with self.assertRaises(ValueError):p.restore_native(m,b,"b"*64,m["sha256"])
 def test_wrong_manifest(self):
    m,b=p.export_native(self.model,"a"*64)
    with self.assertRaises(ValueError):p.restore_native(m,b,"a"*64,"b"*64)
 def test_tied_weights(self):
    m,b=p.export_native(self.model,"a"*64);s=p.unpack(m["tree"],b);s["lm_head.weight"]=s["lm_head.weight"].clone()+1
    tree,raw=p.pack(s);q=p.seal({**{k:v for k,v in m.items() if k!="sha256"},"tree":tree,"payload_sha256":p.digest(raw),"payload_bytes":len(raw)})
    with self.assertRaisesRegex(ValueError,"TIED_WEIGHTS"):p.restore_native(q,raw,"a"*64,q["sha256"])
if __name__=="__main__":unittest.main()
