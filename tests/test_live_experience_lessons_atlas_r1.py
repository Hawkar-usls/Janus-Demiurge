import unittest
from tools.conductor_live_experience_lessons_atlas_r1 import split,fit,predict,evaluate
class LessonPolicyTests(unittest.TestCase):
    # Software controls, not fabricated runtime evidence.
    def test_temporal(self):
        a,b=split([{"root":str(i),"created":f"2026-01-01T00:00:0{i}Z"} for i in range(6)])
        self.assertEqual(len(a),4);self.assertEqual(len(b),2)
    def test_memory(self):
        x=[{"signature":"a","input":["a"],"target":"failure","root":"r","task_id":"t"}]
        majority,memory,c=fit(x)
        self.assertEqual(predict(memory,"a",majority),"failure")
        self.assertEqual(predict(memory,"unknown",majority),"failure")
        self.assertIsNone(evaluate(x,majority,memory)["metrics"]["experience"]["balanced_accuracy"])
