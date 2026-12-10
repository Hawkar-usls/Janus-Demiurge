import unittest
from critic import review, EXAMS

A = "a"*40
B = "b"*40
D = "d"*64

class EgoTest(unittest.TestCase):
    def test_missing(self):
        r=review(A,{})
        self.assertEqual(set(r["results"]),set(EXAMS))
        self.assertTrue(all(v["verdict"]=="UNKNOWN" for v in r["results"].values()))
        self.assertIsNone(r["new_score"])
        self.assertEqual(r["ego_tears"],"LOCKED")
    def test_untrusted_pass(self):
        r=review(A,{EXAMS[0]:{"verdict":"PASS","receipt_sha256":D,"change_sha":A}})
        self.assertEqual(r["results"][EXAMS[0]]["verdict"],"UNKNOWN")
        self.assertFalse(r["authority"])
    def test_fail_retained(self):
        r=review(A,{EXAMS[0]:{"verdict":"FAIL","receipt_sha256":D,"change_sha":A}})
        self.assertEqual(r["results"][EXAMS[0]]["reported_verdict"],"FAIL")
    def test_chain(self):
        a=review(A,{})
        b=review(B,{},a)
        self.assertEqual(b["parent_review_sha256"],a["review_sha256"])
        self.assertEqual(b,review(B,{},a))
    def test_tamper(self):
        a=review(A,{})
        a["new_score"]=10
        with self.assertRaises(ValueError): review(B,{},a)
    def test_replay(self):
        with self.assertRaises(ValueError): review(A,{},review(A,{}))
    def test_wrong_change(self):
        with self.assertRaises(ValueError):
            review(A,{EXAMS[0]:{"verdict":"PASS","receipt_sha256":D,"change_sha":B}})
    def test_bad_exam(self):
        with self.assertRaises(ValueError): review(A,{"INVENTED":{}})
    def test_bad_hash(self):
        with self.assertRaises(ValueError): review("main",{})
    def test_bad_receipt(self):
        with self.assertRaises(ValueError):
            review(A,{EXAMS[0]:{"verdict":"PASS","receipt_sha256":"x","change_sha":A}})

if __name__=="__main__":
    unittest.main()
