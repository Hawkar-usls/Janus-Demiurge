import json,unittest
from pathlib import Path
from tools.maat_lifetime_source_history_r1 import audit
from tools.maat_future_holdout_manifest_r1 import validate

class LifetimeAudit(unittest.TestCase):
    def setUp(self):
        self.gate=json.loads(Path("protocol/MAAT_LIFETIME_SOURCE_FUTURE_HOLDOUT_GATE_R1.json").read_text())
        self.state=json.loads(Path("janus_model/state/JANUS_MODEL_STATE.json").read_text())
    def test_history_stays_hold(self):
        result=audit(self.state,self.gate)
        self.assertGreater(result["historical_rows"],0)
        self.assertFalse(result["complete_g1_g66_coverage_proven"])
        self.assertFalse(result["training_authorized"])
        self.assertEqual(result["status"],"HOLD_LIFETIME_SOURCE_ISOLATION")
    def test_wrong_parent_rejected(self):
        state=dict(self.state,checkpoint_sha256="0"*64)
        with self.assertRaisesRegex(ValueError,"PARENT_CHECKPOINT_MISMATCH"):
            audit(state,self.gate)
    def test_no_fake_holdout(self):
        with self.assertRaisesRegex(ValueError,"PARENT_BIND"):
            validate({},[],self.gate["ocean"]["parent_checkpoint_sha256"])
    def test_incomplete_history_rejected(self):
        parent=self.gate["ocean"]["parent_checkpoint_sha256"]
        m={"parent_checkpoint_sha256":parent,"custodian_role":"INDEPENDENT_MAAT_EXAMINER",
           "freeze_before_training":True,"answer_bytes_accessible_to_trainer":False,
           "answer_bytes_accessible_to_ocean":False,
           "source_commitments":[{"source_identity":"real:1","content_sha256":"a"*64,"group_id":"g1"}]}
        with self.assertRaisesRegex(ValueError,"NO_COMPLETE_TRAINING_SOURCE_LEDGER"):
            validate(m,[],parent)
        with self.assertRaisesRegex(ValueError,"INCOMPLETE_TRAINING_LEDGER"):
            validate(m,[{"membership_proven":False}],parent)
    def test_collision_rejected(self):
        parent=self.gate["ocean"]["parent_checkpoint_sha256"]
        m={"parent_checkpoint_sha256":parent,"custodian_role":"INDEPENDENT_MAAT_EXAMINER",
           "freeze_before_training":True,"answer_bytes_accessible_to_trainer":False,
           "answer_bytes_accessible_to_ocean":False,"independent_readback_verified":True,
           "github_run_id":123,"artifact_digest_sha256":"c"*64,
           "source_commitments":[{"source_identity":"real:1","content_sha256":"a"*64,"group_id":"g1"}]}
        training=[{"membership_proven":True,"source_identity":"real:1","content_sha256":"b"*64,"group_id":"g2"}]
        with self.assertRaisesRegex(ValueError,"HOLDOUT_TRAIN_COLLISION"):
            validate(m,training,parent)

if __name__=="__main__":unittest.main()
