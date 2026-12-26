import hashlib
import unittest
from tools.strong_arms_split_r1 import split

H=hashlib.sha256(b"source").hexdigest()
EVENTS=[{"get_seconds":i,"text":"event-%02d"%i,"source_sha256":H} for i in range(100)]
class TestStrongArms(unittest.TestCase):
    def test_forward(self):
        r=split(EVENTS,1,"FORWARD")
        self.assertEqual(r["visible_indices"],[0])
        self.assertEqual(r["maat"],"HOLD")
    def test_backward(self):
        self.assertEqual(split(EVENTS,1,"BACKWARD")["visible_indices"],[99])
    def test_adaptive_requires_explicit_choices(self):
        with self.assertRaises(ValueError): split(EVENTS,1,"ADAPTIVE")
    def test_adaptive_selection(self):
        chosen=list(range(99,-1,-1))
        self.assertEqual(split(EVENTS,1,"ADAPTIVE",chosen)["visible_indices"],[99])
    def test_invalid_provenance(self):
        with self.assertRaises(ValueError): split([{"get_seconds":0,"text":"x","source_sha256":""}],100,"FORWARD")
    def test_duplicate(self):
        with self.assertRaises(ValueError): split(EVENTS+[EVENTS[0]],100,"FORWARD")
if __name__=="__main__": unittest.main()
