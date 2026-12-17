"""R3E fail-closed preflight: verify frozen chaos bounds and R3D negative exam.
No training or production authority is granted by this checker.
"""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/"protocol/JANUS_HASH_CRYSTAL_ARTMONEY_R3E_INJECT_CHAOS.json"

def verify():
    p=json.loads(P.read_text())
    c=p["predeclared"]
    a=p["admission"]
    assert p["source_generation"]==66 and p["production_authority"] is False
    assert p["automatic_promotion"] is False
    assert p["status"]=="PREFLIGHT_ONLY_NOT_TRAINED"
    assert p["arms"]==["NO_CHAOS_R3D_BASELINE","BOUNDED_CHAOS","SHAM_PERTURBATION"]
    assert c["stagnation_committed_proposals"]>=3
    assert 0<c["max_chaos_events_per_candidate"]<=2
    assert .5<=c["chaos_learning_rate_multiplier_floor"]<=1
    assert 1<=c["chaos_learning_rate_multiplier_cap"]<=1.25
    assert 0<=c["entropy_cap"]<=.1
    for k in ("matched_updates","matched_batches","matched_parent_weights_optimizer_rng","heldout_feedback_forbidden","synthetic_training_rows_forbidden","external_hash_shares_forbidden","source_provenance_fail_closed"):
        assert c[k] is True,k
    for k in ("independent_maat_required","functional_acquisition_required","retention_required","regression_threshold_unchanged","all_five_exams_required","write_to_g66_forbidden"):
        assert a[k] is True,k
    assert p["parent_run"]==50008962744 and p["parent_exam_artifact_id"]==17093819600
    print("R3E_PREFLIGHT_PASS__TRAINING_NOT_EXECUTED__G66_UNCHANGED__G67_HOLD")

if __name__=="__main__":
    verify()
