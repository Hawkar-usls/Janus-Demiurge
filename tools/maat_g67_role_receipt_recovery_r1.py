"""Read-only evidence-led validation/spent-exam receipt recovery. No inferred role membership."""
import json, os, subprocess
from pathlib import Path
from tools import conductor_closed_learning as lane
from tools import conductor_live_experience_train_r1 as native
from janus_model.extensions import generation67_proof as proof

ROOT=Path("runtime/g67-role-recovery-r1")
TRAIN=Path("demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1")
# Explicitly scoped historical sources, not every JSON containing the word exam.
SCOPE=("demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1/",
       "janus_model/contracts/JANUS_GENERATION_67_PROTOCOL_R1.json")
def audit():
    plan=lane.published(TRAIN/"plan.json")
    result=lane.published(TRAIN/"result.json")
    native.need(result["plan"]==plan["sha256"],"PLAN_RESULT_BIND")
    rows=native.historical_rows(plan)
    # Reuse previously independently attested historical row identity.
    native.need(native.sha(rows)==plan["rows_sha256"],"TRAIN_ROWS_BIND")
    paths=subprocess.check_output(["git","ls-tree","-r","--name-only","HEAD","--",*SCOPE],text=True).splitlines()
    # A validation or spent-exam role requires an explicit source-bound receipt.
    # Protocol declarations, model losses, source inventories and plans are not role receipts.
    found={"validation":[],"spent_exam":[]}
    unresolved=[]
    for path in paths:
        if not path.endswith(".json") or path.endswith("/plan.json") or path.endswith("/result.json"):
            continue
        try:
            obj=json.loads(subprocess.check_output(["git","show","HEAD:"+path],timeout=20))
        except (ValueError,subprocess.CalledProcessError):
            continue
        if not isinstance(obj,dict):continue
        role=obj.get("source_role") or obj.get("partition_role")
        if role not in found:continue
        # Only accept explicit source identity, byte digest, and binding to a source receipt.
        if all(isinstance(obj.get(k),str) and obj[k] for k in ("source_id","content_sha256","source_receipt_sha256")) and len(obj["content_sha256"])==64:
            found[role].append({"path":path,"source_id":obj["source_id"],
                                "content_sha256":obj["content_sha256"],
                                "source_receipt_sha256":obj["source_receipt_sha256"],
                                "status":"CLAIMED_ROLE_UNVERIFIED_SOURCE_BYTES"})
        else:
            unresolved.append({"path":path,"role":role,"reason":"MISSING_SOURCE_BOUND_IDENTITY"})
    report={"schema":"janus.maat.g67.role_receipt_recovery.r1",
            "historical_plan_sha256":plan["sha256"],"historical_result_sha256":result["sha256"],
            "historical_rows_sha256":plan["rows_sha256"],"historical_training_rows":len(rows),
            "historical_training_roots":sorted({r["root"] for r in rows}),
            "scope_paths_scanned":len(paths),"role_receipt_claims":found,"unresolved_role_claims":unresolved,
            "validation_membership_proven":False,"spent_exam_membership_proven":False,
            "future_exam_exclusion_complete":False,"semantic_disjointness_proven":False,
            "acquisition_panel_frozen":False,"application_panel_frozen":False,
            "exam_admitted":False,"production_authority":False,"maat_status":"HOLD",
            "next":"OBTAIN_SOURCE_BOUND_VALIDATION_AND_SPENT_EXAM_BYTES_AND_RECEIPTS"}
    report["sha256"]=proof.sha(report)
    return report
def main():
    if any(os.getenv(k)!=v for k,v in (("GITHUB_ACTIONS","true"),("GITHUB_REPOSITORY","Hawkar-usls/Janus-Demiurge"))):
        raise RuntimeError("ACTIONS_ONLY")
    report=audit()
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/"receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("G67_ROLE_RECOVERY="+json.dumps({k:v for k,v in report.items() if k not in ("historical_training_roots","role_receipt_claims","unresolved_role_claims")},sort_keys=True))
if __name__=="__main__":main()
