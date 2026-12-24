"""Read-only historical two-arm gradient witness; never changes native trainer gates."""
import json, os
from pathlib import Path
from collections import Counter
from tools import conductor_live_experience_train_r1 as native
from tools import conductor_closed_learning as lane
from janus_model.extensions import generation67_proof as proof

OUT=Path("runtime/g67-gradient-trace-historical-r1")
BASE=Path("demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1")
HISTORICAL_ARMS=("OWN","EXPERIENCE")

def audit():
    plan=lane.published(BASE/"plan.json")
    result=lane.published(BASE/"result.json")
    native.need(result["plan"]==plan["sha256"] and result["parent"]==plan["parent"]
                and result["producer_run"]==plan["producer_run"],"HIST_PLAN_RESULT_BIND")
    rows=native.historical_rows(plan)  # original immutable source receipts and rows_sha256
    steps=plan["steps_per_arm"]
    native.need(type(steps) is int and steps==24,"HIST_STEPS")
    native.need(set(result["arms"])==set(HISTORICAL_ARMS)
                and set(result["traces"])==set(HISTORICAL_ARMS)
                and result["gradient_updates_new"]==steps*len(HISTORICAL_ARMS),"HIST_ARMS")
    expected=native.live_schedule(rows,steps)
    by_example={native.sha(row):row for row in rows}
    used={}
    for arm in HISTORICAL_ARMS:
        traces=result["traces"][arm]
        native.need(len(traces)==steps and result["arms"][arm]["updates"]==steps,"HIST_TRACE_LENGTH")
        actual=[]
        for ordinal,trace in enumerate(traces,1):
            native.need(trace["ordinal"]==ordinal and trace["source"] in ("OWN","LIVE"),"HIST_TRACE_ORDER")
            if trace["source"]=="LIVE":
                native.need(trace["example"] in by_example,"HIST_EXAMPLE_MISSING")
                row=by_example[trace["example"]]
                actual.append([ordinal,native.sha(row["feature"]),row["target"]])
            else:
                native.need(isinstance(trace.get("batch"),str) and native.HEX.fullmatch(trace["batch"]),"HIST_OWN_BATCH")
        native.need(actual==expected[arm],"HIST_SCHEDULE_MISMATCH")
        used[arm]=actual
    roots={r["root"] for r in rows}
    report={"schema":"janus.maat.g67.historical_two_arm_trace.r1",
            "producer_run":result["producer_run"],"plan_sha256":plan["sha256"],
            "result_sha256":result["sha256"],"historical_rows_sha256":plan["rows_sha256"],
            "training_rows":len(rows),"training_roots":len(roots),
            "historical_arms":list(HISTORICAL_ARMS),
            "verified_gradient_steps":result["gradient_updates_new"],
            "verified_live_steps_by_arm":{k:len(v) for k,v in used.items()},
            "verified_training_root_ids":sorted(roots),
            "verified_training_feature_sha256":sorted({native.sha(r["feature"]) for r in rows}),
            "historical_execution_verified":True,
            "candidate_g67_training_membership_proven":False,
            "validation_membership_proven":False,"spent_exam_membership_proven":False,
            "semantic_disjointness_proven":False,"exam_panel_frozen":False,
            "exam_admitted":False,"maat_status":"HOLD","production_authority":False}
    report["sha256"]=proof.sha(report)
    return report

def main():
    if any(os.getenv(k)!=v for k,v in (("GITHUB_ACTIONS","true"),("GITHUB_REPOSITORY","Hawkar-usls/Janus-Demiurge"))):
        raise RuntimeError("ACTIONS_ONLY")
    report=audit()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"receipt.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("G67_HISTORICAL_TWO_ARM_TRACE="+json.dumps({k:v for k,v in report.items() if k not in ("verified_training_root_ids","verified_training_feature_sha256")},sort_keys=True))
if __name__=="__main__":main()
