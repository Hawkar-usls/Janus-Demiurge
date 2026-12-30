import unittest
from tools.conductor_organ_hibernation_r1 import initial, transition, recovery_decision, digest

class HibernationTest(unittest.TestCase):
    def test_lifecycle(self):
        s=initial("CHRONOS")
        for event in ("WAKE","START","CHECKPOINT"):
            s=transition(s,event,event.lower(),expected_generation=s["generation"])
        s=transition(s,"SLEEP","sleep",checkpoint_sha256="a"*64,expected_generation=3)
        self.assertEqual(s["state"],"HIBERNATING")
        self.assertEqual(s["checkpoint_sha256"],"a"*64)
        self.assertEqual(s["generation"],4)
    def test_duplicate_event_idempotent(self):
        s=transition(initial("A"),"WAKE","id1")
        self.assertEqual(transition(s,"WAKE","id1"),s)
    def test_stale_generation(self):
        with self.assertRaisesRegex(ValueError,"STALE_GENERATION"):
            transition(initial("A"),"WAKE","x",expected_generation=2)
    def test_idle_does_not_wake_without_event(self):
        self.assertEqual(initial("A")["state"],"HIBERNATING")
        with self.assertRaisesRegex(ValueError,"TRANSITION_DENIED"):
            transition(initial("A"),"START","x")
    def test_sleep_requires_checkpoint(self):
        s=initial("A")
        for e in ("WAKE","START","CHECKPOINT"):
            s=transition(s,e,e)
        with self.assertRaisesRegex(ValueError,"CHECKPOINT_SHA_HOLD"):
            transition(s,"SLEEP","sleep")
    def test_failover_is_advisory(self):
        self.assertEqual(recovery_decision(initial("A"),latest_run_status="completed",latest_run_conclusion="failure"),"RECOVERY_PROPOSAL_ONLY")
        self.assertEqual(recovery_decision(initial("A"),latest_run_status="in_progress",latest_run_conclusion=None),"HOLD_RUN_NOT_TERMINAL")
    def test_digest_stable(self):
        self.assertEqual(digest({"a":1,"b":2}),digest({"b":2,"a":1}))

if __name__=="__main__":
    unittest.main()
