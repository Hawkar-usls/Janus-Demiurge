import unittest
from tools.janus_generation_controller_r1 import decide,digest,EXAMS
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
if __name__=="__main__":unittest.main()
