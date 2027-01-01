import unittest
from collections import Counter
from tools.beacon_external_receiver import sha
from tools.conductor_live_experience_curriculum_r2 import paired_schedule

class MatchedCurriculumPolicyTests(unittest.TestCase):
    # Policy fixtures only. Never fed into a learner or prospective exam.
    def setUp(self):
        self.rows=[{"feature":[1,2,3],"target":"success"},
                   {"feature":[1,2,4],"target":"failure"},
                   {"feature":[8,9,10],"target":"success"},
                   {"feature":[8,9,11],"target":"failure"}]
        self.control=[[2*(i+1),sha(self.rows[j]["feature"]),self.rows[j]["target"]]
                      for i,j in enumerate([1,3,0,2,1,3,0,2])]
        self.legacy={"OWN":[],"EXPERIENCE":self.control,"REPLAY_BALANCED":[]}
    def test_matched_exposure_and_ordinals(self):
        a=paired_schedule(self.rows,self.legacy)
        b=a["REPLAY_BALANCED"]
        self.assertEqual(a["EXPERIENCE"],self.control)
        self.assertNotEqual(b,self.control)
        self.assertEqual([r[0] for r in b],[r[0] for r in self.control])
        self.assertEqual(Counter(tuple(r[1:]) for r in b),Counter(tuple(r[1:]) for r in self.control))
        self.assertEqual(b,paired_schedule(list(reversed(self.rows)),self.legacy)["REPLAY_BALANCED"])
        self.assertEqual(b[0][2],"success")
        self.assertEqual(b[1][2],"failure")
    def test_conflicting_label_rejected(self):
        with self.assertRaises(ValueError):
            paired_schedule(self.rows+[{"feature":[1,2,3],"target":"failure"}],self.legacy)
    def test_mismatched_control_rejected(self):
        with self.assertRaises(ValueError):
            paired_schedule(self.rows,dict(self.legacy,EXPERIENCE=[[2,"missing","success"]]))
    def test_no_both_classes(self):
        with self.assertRaises(ValueError):
            paired_schedule(self.rows,dict(self.legacy,EXPERIENCE=[self.control[0]]))
