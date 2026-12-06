import json,tempfile,unittest,copy,base64,math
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
    def test_transaction_idempotence_and_rollback_fixture(self):
        # Synthetic transaction fixture only, not model improvement evidence.
        b=a.seal({"schema":a.SCHEMA,"base_sha256":a.BASE,"source_manifest":a.SOURCE,"source_archive":a.ARCHIVE,"source_report":a.REPORT,"tensors":{k:base64.b64encode(bytes(math.prod(v)*8)).decode() for k,v in a.SHAPES.items()}})
        m={"adaptive":{"before":1.,"after":.9},"anchor":{"before":1.,"after":1.},"functional":{"n":32,"lost":0,"won":1}}
        r=a.seal({"schema":"janus.evolution.native_audit.v1","policy":a.POLICY,"bundle_sha256":b["sha256"],"base_sha256":a.BASE,"status":"ADMITTED","contract_sha256":a.contract_identity()["contract_sha256"],"metrics":m,"run":"fixture1"})
        r2=a.seal({**{k:v for k,v in r.items() if k!="sha256"},"run":"fixture2"})
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);ptr=a.activate(p,b,r,a.BASE,None)
            self.assertEqual(a.load_active(p,a.BASE),b)
            self.assertEqual(a.activate(p,b,r2,a.BASE,ptr["sha256"]),ptr)
            self.assertEqual(a.rollback(p,a.BASE,ptr["sha256"]),"BASE_ONLY")
            self.assertFalse((p/"active.json").exists())
            ptr2=a.activate(p,b,r2,a.BASE,None)
            self.assertNotEqual(ptr2["receipt_sha256"],ptr["receipt_sha256"])
            self.assertEqual(a.load_active(p,a.BASE),b)
if __name__=="__main__":unittest.main()
