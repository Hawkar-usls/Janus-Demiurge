import unittest
from pathlib import Path
from critic import seal
from journal import append, empty, validate, verify_baseline, training_diagnostic

A="a"*40
B="b"*40
C="c"*40

class JournalTest(unittest.TestCase):
    def test_baseline(self):
        verify_baseline(Path(__file__).with_name("founding_review.json"))
    def test_chain_and_failure(self):
        j=append(empty(),[(A,[{"status":"FAIL"}]),(B,[])])
        self.assertEqual(validate(j),{A,B})
        self.assertEqual(j["records"][0]["evidence"][0]["status"],"FAIL")
        self.assertEqual(j["records"][1]["parent"],j["records"][0]["digest"])
    def test_nonadjacent_replay(self):
        j=append(empty(),[(A,[]),(B,[])])
        with self.assertRaises(ValueError): append(j,[(A,[])])
    def test_tamper_and_reseal(self):
        j=append(empty(),[(A,[]),(B,[])])
        j["records"][0]["new_score"]=10
        j["records"][0]["digest"]=seal({k:v for k,v in j["records"][0].items() if k!="digest"})
        j["seal"]=seal({k:v for k,v in j.items() if k!="seal"})
        with self.assertRaises(ValueError): validate(j)
    def test_locked_even_with_pass(self):
        j=append(empty(),[(A,[{"status":"PASS"}])])
        self.assertEqual(j["records"][0]["ego_tears"],"LOCKED")
        self.assertIsNone(j["records"][0]["new_score"])
    def test_regression(self):
        d=training_diagnostic({"incumbent_eval_loss":1.0,"candidate_eval_loss":1.1})
        self.assertEqual(d["metrics"]["adaptive"]["verdict"],"REPORTED_REGRESSION")
        self.assertEqual(d["metrics"]["anchor"]["verdict"],"UNKNOWN")
        self.assertFalse(d["independent"])
    def test_bad_numeric(self):
        for a in (True,float("nan"),0,-1,None):
            d=training_diagnostic({"incumbent_eval_loss":a,"candidate_eval_loss":1})
            self.assertEqual(d["metrics"]["adaptive"]["verdict"],"UNKNOWN")
    def test_idempotent_empty(self):
        j=append(empty(),[(A,[])])
        self.assertEqual(j,append(j,[]))
