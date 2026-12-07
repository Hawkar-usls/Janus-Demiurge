import copy
import hashlib
import pathlib
import subprocess
import tempfile
import unittest
from critic import BASELINE, EXAMS, seal
from incorruptible import assess, canonical, shadow_plan

class SignedExamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.p=pathlib.Path(cls.tmp.name)
        subprocess.run(["openssl","genpkey","-algorithm","ED25519","-out",str(cls.p/"private")],check=True)
        subprocess.run(["openssl","pkey","-in",str(cls.p/"private"),"-pubout","-out",str(cls.p/"public")],check=True)
        cls.key=(cls.p/"public").read_bytes()
    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
    def setUp(self):
        bank=seal([format(i,"064x") for i in range(4)])
        cfg={"bank_sha256":bank,"compute_profile_sha256":"c"*64,
             "min_tasks":4,"min_correct_bps":7500,"min_gain_bps":2500}
        self.policy={"schema":"janus.ego.exam_policy.v1","custodian":"TEST_ONLY",
                     "key_sha256":hashlib.sha256(self.key).hexdigest(),
                     "exams":{e:dict(cfg) for e in EXAMS}}
        self.pin=seal(self.policy)
        self.receipt={"schema":"janus.ego.exam_receipt.v1","baseline":BASELINE,
             "policy_sha256":self.pin,"custodian":"TEST_ONLY","target":"a"*40,
             "predecessor":"b"*40,"exam":EXAMS[0],"bank_sha256":bank,
             "compute_profile_sha256":"c"*64,"external_llm":False,
             "rows":[{"id":format(i,"064x"),"before":i<2,"after":i<3,"control":i<2} for i in range(4)]}
    def sign(self):
        (self.p/"payload").write_bytes(canonical(self.receipt))
        subprocess.run(["openssl","pkeyutl","-sign","-inkey",str(self.p/"private"),
                        "-rawin","-in",str(self.p/"payload"),"-out",str(self.p/"sig")],check=True)
        return (self.p/"sig").read_bytes()
    def check(self,sig=None):
        return assess(self.receipt,self.sign() if sig is None else sig,self.key,
                      self.policy,self.pin,"a"*40,"b"*40)
    def test_signed_pass(self):
        r=self.check()
        self.assertEqual((r["verdict"],r["before"],r["after"],r["control"]),("PASS",2,3,2))
    def test_tamper_signature(self):
        sig=self.sign()
        self.receipt["rows"][3]["after"]=True
        with self.assertRaises(ValueError): self.check(sig)
    def test_wrong_target(self):
        self.receipt["target"]="f"*40
        with self.assertRaises(ValueError): self.check()
    def test_wrong_predecessor(self):
        self.receipt["predecessor"]="f"*40
        with self.assertRaises(ValueError): self.check()
    def test_policy_drift(self):
        self.policy["exams"][EXAMS[0]]["min_gain_bps"]=1
        with self.assertRaises(ValueError): self.check()
    def test_wrong_key(self):
        self.policy["key_sha256"]="0"*64
        self.pin=seal(self.policy)
        self.receipt["policy_sha256"]=self.pin
        with self.assertRaises(ValueError): self.check()
    def test_regression_despite_gain(self):
        self.receipt["rows"][0]["after"]=False
        self.receipt["rows"][3]["after"]=True
        r=self.check()
        self.assertEqual((r["verdict"],r["protected_losses"]),("FAIL",1))
    def test_equal_control(self):
        self.receipt["rows"][2]["control"]=True
        self.assertEqual(self.check()["verdict"],"FAIL")
    def test_duplicate_item(self):
        self.receipt["rows"][3]["id"]=self.receipt["rows"][0]["id"]
        with self.assertRaises(ValueError): self.check()
    def test_changed_item_membership(self):
        self.receipt["rows"][3]["id"]="e"*64
        with self.assertRaises(ValueError): self.check()
    def test_external_llm(self):
        self.receipt["external_llm"]=True
        with self.assertRaises(ValueError): self.check()
    def test_bank_mismatch(self):
        self.receipt["bank_sha256"]="d"*64
        with self.assertRaises(ValueError): self.check()
    def test_budget_and_debt(self):
        p=shadow_plan({EXAMS[0]:{"verdict":"FAIL"}},1)
        self.assertEqual((p["open_debt"],p["confirmed_failures"],p["unknown"]),(8,1,7))
        self.assertEqual(len(p["proposals"]),1)
        self.assertFalse(p["proposals"][0]["authority"])
        self.assertEqual(shadow_plan({},0)["proposals"],[])
    def test_no_tears_even_all_pass(self):
        p=shadow_plan({e:{"verdict":"PASS"} for e in EXAMS},8)
        self.assertEqual(p["ego_tears"],"LOCKED")
        self.assertIsNone(p["new_score"])
        self.assertIsNone(p["forecast"])
