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


    def test_real_committed_cycle_ocean_return(self):
        import json
        from pathlib import Path
        from tools.conductor_organ_hibernation_r1 import restore_cycle_checkpoint, ocean_handoff
        receipt=json.loads(Path("demiurge/conductor/runs/demiurge-20261223T161147Z-b50b5e71.json").read_bytes())
        expected="b6cc8aba18af11dcbc8167ff1638e6b76862162d283df3ee889f0649100b6b85"
        checkpoint=restore_cycle_checkpoint(receipt,expected)
        self.assertEqual(checkpoint["organs"][0]["identity"]["run_id"],51378336256)
        self.assertEqual(checkpoint["organs"][0]["lifecycle"]["state"],"RECOVERING")
        returned=ocean_handoff(checkpoint)
        self.assertEqual(returned["status"],"OBSERVED_HOLD")
        self.assertFalse(returned["training_authorized"])
        self.assertFalse(returned["auto_replay"])
        self.assertEqual(returned["source_content_sha256"],checkpoint["checkpoint_sha256"])
        receipt["github_native_r1"]={"checkpoint":checkpoint,"ocean":returned}
        self.assertEqual(restore_cycle_checkpoint(receipt,digest(receipt)),checkpoint)
        receipt["github_native_r1"]["ocean"]["training_authorized"]=True
        with self.assertRaisesRegex(ValueError,"PERSISTED_LIFECYCLE_DRIFT"):
            restore_cycle_checkpoint(receipt,digest(receipt))

    def test_resealed_checkpoint_cannot_grant_training_or_replay(self):
        import json
        from pathlib import Path
        from tools.conductor_organ_hibernation_r1 import cycle_checkpoint, verify_cycle_checkpoint
        receipt=json.loads(Path("demiurge/conductor/runs/demiurge-20261223T161147Z-b50b5e71.json").read_bytes())
        for field,val in (("training_admitted",True),("auto_replay",True)):
            checkpoint=cycle_checkpoint(receipt)
            checkpoint[field]=val
            checkpoint["checkpoint_sha256"]=digest({k:v for k,v in checkpoint.items() if k!="checkpoint_sha256"})
            with self.assertRaisesRegex(ValueError,"LIFECYCLE_CHECKPOINT_HOLD"):
                verify_cycle_checkpoint(checkpoint)

if __name__=="__main__":
    unittest.main()
