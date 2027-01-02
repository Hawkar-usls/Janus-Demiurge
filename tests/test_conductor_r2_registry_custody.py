import unittest
from tools.conductor_r2_bell_bridge import observe_bell
from tools.conductor_r2_registry_custody import registry_candidate
H = "a"*40
B = {"schema":"janus.bell.renewal.v1","status":"RENEWAL_CANDIDATE",
     "main_sha":H,"receipt_sha256":"b"*64,"authority_delta":0,
     "failure_recovery_authorized":False}
class CustodyTests(unittest.TestCase):
    def test_candidate_does_not_forge_registry_pass(self):
        o=observe_bell(B,event_id="run-1",main_sha=H)
        x=registry_candidate(o,run_id=12345678,run_attempt=1,head_sha=H,
                             artifact_name="conductor-r2-organism-observation-12345678")
        self.assertEqual(x["registry_admission"],"HOLD_PENDING_REGISTRY_SCHEMA_AND_REMOTE_READBACK")
        self.assertFalse(x["promotion_authority"])
    def test_reject_mismatch(self):
        o=observe_bell(B,event_id="run-1",main_sha=H)
        with self.assertRaises(ValueError):
            registry_candidate(o,run_id=12345678,run_attempt=1,head_sha="c"*40,
                               artifact_name="conductor-r2-organism-observation-12345678")
        with self.assertRaises(ValueError):
            registry_candidate(o,run_id=12345678,run_attempt=1,head_sha=H,
                               artifact_name="wrong")
if __name__=="__main__": unittest.main()
