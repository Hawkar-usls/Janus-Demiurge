import unittest
from unittest.mock import patch
from journal import empty, append, START
from living import federation, proposals, report, MAPPING, TRAINING

class LivingTest(unittest.TestCase):
    def test_all_organs(self):
        rows=federation(lambda r:"a"*40)
        self.assertEqual(len(rows),44)
        self.assertEqual(sum(r["observation"]=="REPOSITORY_HEAD_OBSERVED" for r in rows),len(MAPPING))
        self.assertTrue(all(r["competence"]=="UNKNOWN" for r in rows))
    def test_unavailable(self):
        def unavailable(repo): raise OSError("unavailable")
        rows=federation(unavailable)
        self.assertTrue(all(r["head"] is None for r in rows))
        self.assertEqual(sum(r["observation"]=="UNAVAILABLE" for r in rows),len(MAPPING))
    def test_actual_baseline(self):
        q=proposals(empty())
        self.assertTrue(any(r["source_commit"]==TRAINING and r["metrics"]==["adaptive","anchor"] for r in q))
        self.assertTrue(all(not r["dispatch_authority"] and not r["training_authority"] for r in q))
    def test_fabricated_history(self):
        j=append(empty(),[("a"*40,[])])
        with self.assertRaises(ValueError): proposals(j)
    def test_report(self):
        r=report(empty(),lambda repo:"a"*40)
        self.assertEqual(r["debt"]["independent_exam_unknown"],8)
        self.assertEqual(r["ego_tears"],"LOCKED")
        self.assertIsNone(r["new_score"])
        self.assertIsNone(r["forecast"])
        self.assertEqual(r["paid_model_calls"],0)
        self.assertEqual(r["catch_up"],{"target":None,"complete":None})
    def test_invalid_head(self):
        rows=federation(lambda r:"main")
        self.assertTrue(all(r["head"] is None for r in rows))
