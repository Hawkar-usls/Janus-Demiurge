import unittest
from janus_model.extensions import selective_evolution as s
class Selective(unittest.TestCase):
    def test_scope(self):
        p="If 2>1, answer y; otherwise z."
        self.assertTrue(s.scope(p,p))
        self.assertFalse(s.scope(p,p[3:]))
        self.assertFalse(s.scope(p+" Explain.",p+" Explain."))
        self.assertFalse(s.scope("ordinary question","ordinary question"))
    def test_router(self):
        p="If 2>1, answer y; otherwise z."
        r={"weight":[0.]*512,"bias":3.,"threshold":s.THRESHOLD}
        s.valid_router(r);self.assertTrue(s.choose(r,p,p))
        r["bias"]=-3.;self.assertFalse(s.choose(r,p,p))
        self.assertFalse(s.choose(r,"hello","hello"))
    def test_disjoint(self):
        a=s.data("cal");b=s.data("test")
        self.assertEqual(len(a),64);self.assertEqual(len(b),64)
        self.assertFalse({x["prompt"] for x in a}&{x["prompt"] for x in b})
    def test_gate(self):
        m={"target":{"n":32,"won":4,"lost":0,"activated":4},"outside":{"n":32,"activated":0,"same":32},"calibration":{"positives":4,"negatives":60,"steps":240},"adaptive":{"n":24,"exact":24,"activated":0,"before":1.,"after":1.},"anchor":{"n":24,"exact":24,"activated":0,"before":1.,"after":1.}}
        self.assertTrue(s.verify_gate(m));m["target"]["lost"]=1;self.assertFalse(s.verify_gate(m))
if __name__=="__main__":unittest.main()
