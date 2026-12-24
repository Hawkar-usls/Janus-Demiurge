import unittest
from tools.desert_rose_experience_admission_r1 import assess
BASE={"event_id":"actions/runs/51458053365","event_sha256":"a"*64,"source_isolation_sha256":"b"*64,"provenance_sha256":"c"*64,"source_isolation":"PASS","provenance":"PASS","deduplication":"PASS","exam_boundary":"PASS","real_observation":True,"candidate_generation":67,"parent_generation":66}
class TestAdmission(unittest.TestCase):
    def test_eligible_never_trains(self):
        x=assess(BASE)
        self.assertEqual(x["admission"],"ELIGIBLE_FOR_INDEPENDENT_TRAINER_REVIEW")
        self.assertFalse(x["training_authority"])
        self.assertEqual(x["gradient_updates"],0)
    def test_unknown_is_hold(self):
        x=assess(dict(BASE,exam_boundary="UNKNOWN"))
        self.assertEqual(x["admission"],"HOLD")
    def test_synthetic_is_hold(self):
        x=assess(dict(BASE,real_observation=False))
        self.assertEqual(x["admission"],"HOLD")
    def test_payload_is_rejected(self):
        with self.assertRaisesRegex(ValueError,"ADMISSION_SCHEMA"):
            assess(dict(BASE,exam_answers="leak"))
if __name__=="__main__": unittest.main()
