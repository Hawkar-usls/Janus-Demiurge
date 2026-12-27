import unittest
import hashlib,json,tempfile
from pathlib import Path
from tools.janus_generation_controller_r1 import decide,digest,EXAMS,read_champion_state
P="a"*64
C="b"*64
def signed(kind,**fields):
    x={"kind":kind,"parent_sha256":P,"candidate_sha256":C,"status":"PASS",**fields}
    x["sha256"]=digest(x)
    return x
def evidence():
    return {"generation":67,"parent_sha256":P,"candidate_sha256":C,
            "hereditary_state":signed("hereditary_state",**{k:True for k in ("weights_restored","adamw_restored","python_rng_restored","torch_rng_restored","batch_rng_restored","survive_maps_restored")}),
            "source_isolation":signed("source_isolation",**{k:True for k in ("training_membership_proven","validation_membership_proven","spent_exam_excluded","semantic_disjointness_proven","pre_scoring_freeze_proven")}),
            "survive":signed("survive"),
            "independent_maat":signed("independent_maat",exams={k:"PASS" for k in EXAMS})}
class TestGenerationController(unittest.TestCase):
    def setUp(self):self.state={"generation":66,"champion_sha256":P}
    def test_no_candidate_holds(self):self.assertEqual(decide(self.state,{})["decision"],"HOLD")
    def test_parent_mismatch_holds(self):
        e=evidence();e["parent_sha256"]="c"*64
        self.assertEqual(decide(self.state,e)["decision"],"HOLD")
    def test_missing_exam_holds(self):
        e=evidence();e["independent_maat"]["exams"]["AUTONOMY"]="HOLD"
        e["independent_maat"]["sha256"]=digest({k:v for k,v in e["independent_maat"].items() if k!="sha256"})
        self.assertEqual(decide(self.state,e)["decision"],"HOLD")
    def test_explicit_failure_rejects(self):
        e=evidence();e["survive"]["status"]="FAIL"
        e["survive"]["sha256"]=digest({k:v for k,v in e["survive"].items() if k!="sha256"})
        self.assertEqual(decide(self.state,e)["decision"],"REJECT")
    def test_forged_hash_holds(self):
        e=evidence();e["hereditary_state"]["adamw_restored"]=False
        self.assertEqual(decide(self.state,e)["decision"],"HOLD")
    def test_full_receipts_are_not_production_authority(self):
        r=decide(self.state,evidence())
        self.assertEqual(r["decision"],"ELIGIBLE_FOR_SEPARATE_ATOMIC_PROMOTION")
        self.assertFalse(r["production_authority"])
        self.assertEqual(r["next_champion_sha256"],P)
    def test_previous_eligible_receipt_is_stale_after_parent_advance(self):
        r=decide({"generation":67,"champion_sha256":C},evidence())
        self.assertEqual(r["decision"],"HOLD")
        self.assertEqual(r["next_champion_sha256"],C)

class TestCanonicalState(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.ck=self.root/"janus_model/checkpoints/promoted.pt"
        self.st=self.root/"janus_model/state/JANUS_MODEL_STATE.json"
        self.ck.parent.mkdir(parents=True)
        self.st.parent.mkdir(parents=True)
        self.ck.write_bytes(b"unit-test checkpoint bytes, not a model")
        self.sha=hashlib.sha256(self.ck.read_bytes()).hexdigest()
        self.native={"schema":"janus.model.state.v1","status":"NATIVE_MODEL_PROMOTED",
                     "promotion_count":68,"checkpoint_sha256":self.sha}
        self.st.write_text(json.dumps(self.native))
    def test_verified_canonical_state_ignores_runtime_override(self):
        override=self.root/"runtime/generation-controller/champion.json"
        override.parent.mkdir(parents=True)
        override.write_text(json.dumps({"generation":999,"champion_sha256":C}))
        s=read_champion_state(self.root)
        self.assertEqual((s["generation"],s["champion_sha256"]),(68,self.sha))
        self.assertEqual(s["state_canonical_sha256"],digest(self.native))
    def test_checkpoint_mismatch_fails_closed(self):
        self.ck.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"CHAMPION_INCUMBENT_STATE_MISMATCH"):
            read_champion_state(self.root)
    def test_missing_state_does_not_fall_back(self):
        self.st.unlink()
        with self.assertRaises(OSError):
            read_champion_state(self.root)
    def test_rollback_identity_is_not_inferred(self):
        self.native["rollback_count"]=1
        self.st.write_text(json.dumps(self.native))
        with self.assertRaisesRegex(ValueError,"CANONICAL_GENERATION_IDENTITY_UNPROVEN"):
            read_champion_state(self.root)
if __name__=="__main__":unittest.main()
