import json,tempfile,unittest,copy
from pathlib import Path
from janus_model.extensions import evolution_admission as a
class TestAdmission(unittest.TestCase):
    def test_gate_rejects_regression(self):
        m={"adaptive":{"before":1.,"after":1.1},"anchor":{"before":1.,"after":.9},"functional":{"n":32,"lost":0,"won":1}}
        self.assertFalse(a.gate(m))
    def test_gate_rejects_no_skill(self):
        m={"adaptive":{"before":1.,"after":.9},"anchor":{"before":1.,"after":.9},"functional":{"n":32,"lost":0,"won":0}}
        self.assertFalse(a.gate(m))
    def test_gate_rejects_lost_skill(self):
        m={"adaptive":{"before":1.,"after":.9},"anchor":{"before":1.,"after":.9},"functional":{"n":32,"lost":1,"won":2}}
        self.assertFalse(a.gate(m))
    def test_gate_accepts_bounded_gain(self):
        m={"adaptive":{"before":1.,"after":.9},"anchor":{"before":1.,"after":1.},"functional":{"n":32,"lost":0,"won":1}}
        self.assertTrue(a.gate(m))
    def test_stale_cas(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"STALE_ACTIVE"):a.activate(Path(tmp),{}, {},a.BASE,"wrong")
    def test_stale_base(self):
        with self.assertRaises(ValueError):a.decode({}, "wrong")
    def test_unknown_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            a.atomic(Path(tmp)/"active.json",{"schema":"bad"})
            with self.assertRaises(ValueError):a.load_active(Path(tmp),a.BASE)
if __name__=="__main__":unittest.main()
