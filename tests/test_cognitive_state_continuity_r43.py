import unittest
from janus_model.cognitive_state_continuity_r43 import advance,envelope,validate_handoff
from janus_model.cognitive_virtual_memory_r42 import pair_pages,truth
from janus_model.cognitive_innervation_r2 import seal
class Continuity(unittest.TestCase):
    def sample(self):
        p,_=pair_pages(9,8)
        s,t,r=advance(None,None,p,"EXACT",0,4,0,None)
        h=envelope({"task":"t","mode":"EXACT","checkpoint":"c","head_hash":"h","pages_sha256":seal(p),"next":4,"state":s,"tip":t,"rows":r})
        return p,h
    def test_resume(self):
        p,h=self.sample()
        b=validate_handoff(h,"t",p,"EXACT","c","h",h["sha256"])
        s,t,r=advance(None,None,p,"EXACT",4,8,b["state"],b["tip"])
        full,ft,fr=advance(None,None,p,"EXACT",0,8,0,None)
        self.assertEqual((s,t),(full,ft));self.assertEqual(b["rows"]+r,fr);self.assertEqual(s,truth(p))
    def test_tamper(self):
        p,h=self.sample()
        bad={**h,"state":1-h["state"]}
        with self.assertRaises(ValueError):validate_handoff(bad,"t",p,"EXACT","c","h",h["sha256"])
    def test_stale(self):
        p,h=self.sample()
        with self.assertRaises(ValueError):validate_handoff(h,"t",p,"EXACT","wrong","h",h["sha256"])
    def test_resealed_wrong_tip(self):
        p,h=self.sample()
        b={k:v for k,v in h.items() if k!="sha256"};b["tip"]="bad";bad=envelope(b)
        with self.assertRaises(ValueError):validate_handoff(bad,"t",p,"EXACT","c","h",bad["sha256"])
