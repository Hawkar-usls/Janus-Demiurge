"""Reconstruct historical LIVE gradient membership; never authorize an exam."""
import json,os
from collections import Counter
from pathlib import Path
from janus_model.extensions import generation67_proof as proof
from janus_model.extensions import g67_prospective_panels as panels
from tools import conductor_live_experience_train_r1 as native
from tools import conductor_closed_learning as lane

OUT=Path("runtime/g67-gradient-trace-r5")
BASE=Path("demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1")
def audit():
    plan=lane.published(BASE/"plan.json")
    result=lane.published(BASE/"result.json")
    native.need(result["plan"]==plan["sha256"] and result["parent"]==plan["parent"] and
                result["producer_run"]==plan["producer_run"],"R5_PLAN_RESULT_BIND")
    rows=native.historical_rows(plan) # verifies source receipts and exact rows_sha256
    schedule=native.witnessed_schedule(result,rows,plan["steps_per_arm"])
    observed=panels.verified_observations(proof.load_protocol())
    inv_roots={r["root"] for r in observed}
    inv_features={r["feature_sha256"] for r in observed}
    training_roots={r["root"] for r in rows}
    training_features={proof.sha(r["feature"]) for r in rows}
    live_steps=sum(len(v) for v in schedule.values())
    # Feature encoder context may differ across historical and current observations.
    # An absent overlap is NOT semantic or task-level independence.
    report={"schema":"janus.maat.g67.gradient_trace_audit.r5",
            "plan_sha256":plan["sha256"],"result_sha256":result["sha256"],
            "historical_rows_sha256":plan["rows_sha256"],
            "historical_training_rows":len(rows),"historical_training_roots":len(training_roots),
            "witnessed_live_gradient_steps":live_steps,
            "witnessed_total_gradient_steps":result["gradient_updates_new"],
            "live_steps_by_arm":{k:len(v) for k,v in schedule.items()},
            "inventory_roots":len(inv_roots),"inventory_features":len(inv_features),
            "training_inventory_root_overlap":len(training_roots&inv_roots),
            "training_inventory_feature_overlap":len(training_features&inv_features),
            "feature_encoder_context":plan["elastic_context"]["candidate_context"],
            "inventory_encoder_context":proof.load_protocol()["baseline"]["configuration"]["context_length"],
            "historical_execution_verified":True,
            "candidate_g67_training_membership_proven":False,
            "validation_membership_proven":False,"spent_exam_membership_proven":False,
            "semantic_disjointness_proven":False,"exam_panel_frozen":False,
            "candidate_scored":False,"exam_admitted":False,"maat_status":"HOLD",
            "reason":"HISTORICAL_EXPERIMENT_NOT_G67_CANDIDATE_AND_EXAM_EXCLUSIONS_UNPROVEN"}
    report["sha256"]=proof.sha(report)
    return report
def main():
    if any(os.getenv(k)!=v for k,v in (("GITHUB_ACTIONS","true"),("GITHUB_REPOSITORY","Hawkar-usls/Janus-Demiurge"),("GITHUB_REF","refs/heads/main"))):raise RuntimeError("MAIN_ACTIONS_ONLY")
    report=audit();OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"receipt.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("G67_GRADIENT_TRACE_AUDIT="+json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
