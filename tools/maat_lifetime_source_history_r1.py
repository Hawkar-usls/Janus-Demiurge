"""Read-only historical source evidence ledger; absence of provenance is UNKNOWN, never PASS.

This inventories committed native state history, not actual gradient memberships.
No training or exam answer bytes are loaded or exported.
"""
import hashlib
import json
import os
from pathlib import Path

STATE = Path("janus_model/state/JANUS_MODEL_STATE.json")
GATE = Path("protocol/MAAT_LIFETIME_SOURCE_FUTURE_HOLDOUT_GATE_R1.json")
OUT = Path("runtime/maat-lifetime-source-r1/history.json")
HEX = set("0123456789abcdef")

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()

def valid_sha(s):
    return isinstance(s,str) and len(s)==64 and set(s.lower())<=HEX

def audit(state,gate):
    required=gate["ocean"]["parent_checkpoint_sha256"]
    if state["checkpoint_sha256"]!=required:
        raise ValueError("PARENT_CHECKPOINT_MISMATCH")
    history=state.get("history",[])
    if not isinstance(history,list) or not history:
        raise ValueError("MISSING_NATIVE_HISTORY")
    rows=[]
    for i,h in enumerate(history):
        if not isinstance(h,dict):
            raise ValueError("INVALID_HISTORY_ROW")
        row={"ordinal":i,"run_id":str(h.get("run_id","")),"event":h.get("event"),
             "checkpoint_sha256":h.get("checkpoint_sha256"),
             "source_commit":h.get("source_commit"),
             "source_digest":h.get("source_digest"),
             "generation":h.get("generation"),
             "training_membership_sha256":h.get("training_membership_sha256"),
             "validation_membership_sha256":h.get("validation_membership_sha256"),
             "exam_membership_sha256":h.get("exam_membership_sha256")}
        # source_digest is a source commitment, not proof of exact gradient inputs.
        row["source_commitment_present"]=valid_sha(row["source_digest"])
        row["actual_training_membership_proven"]=valid_sha(row["training_membership_sha256"])
        row["validation_membership_proven"]=valid_sha(row["validation_membership_sha256"])
        row["exam_membership_proven"]=valid_sha(row["exam_membership_sha256"])
        row["status"]="UNKNOWN" if not all((row["actual_training_membership_proven"],
                row["validation_membership_proven"],row["exam_membership_proven"])) else "UNVERIFIED_CLAIM"
        rows.append(row)
    return {"schema":"janus.maat.native_lifetime_history_inventory.r1",
            "parent_checkpoint_sha256":required,"state_sha256":digest(state),
            "historical_rows":len(rows),"rows":rows,
            "scope":"COMMITTED_NATIVE_STATE_HISTORY_NOT_COMPLETE_G1_G66_GRADIENT_PROVENANCE",
            "complete_g1_g66_coverage_proven":False,
            "executed_gradient_membership_proven":False,
            "future_holdout_freeze_proven":False,
            "training_authorized":False,"status":"HOLD_LIFETIME_SOURCE_ISOLATION"}

def main():
    if os.getenv("GITHUB_ACTIONS")!="true" or os.getenv("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge":
        raise RuntimeError("ACTIONS_REPO_ONLY")
    result=audit(json.loads(STATE.read_text()),json.loads(GATE.read_text()))
    result["sha256"]=digest(result)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print("MAAT_HISTORY_SUMMARY="+json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True))

if __name__=="__main__":
    main()
