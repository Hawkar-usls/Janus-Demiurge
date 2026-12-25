"""Fail-closed event-driven evolutionary branch gate.
No candidate generation on HOLD; no champion writes; consumes real independent receipts.
"""
import json,os,sys
from pathlib import Path
from janus_model.extensions import native_portable as portable

def evaluate(receipt):
    if receipt.get("schema")!="janus.evolution.g68.independent_branches.r1" or not portable.verify(receipt):
        raise ValueError("UNVERIFIED_INDEPENDENT_RECEIPT")
    if receipt.get("promotion_authority") is not False or receipt.get("selected_successor") is not None:
        raise ValueError("UNEXPECTED_PROMOTION_AUTHORITY")
    branches=receipt.get("candidate_sha256",{})
    if set(branches)!={"G67","G68-A","G68-B"} or receipt.get("g68_b_cold_restore")!="PASS" or receipt.get("rng_restore")!="PASS":
        raise ValueError("INCOMPLETE_HEREDITARY_PROOF")
    required=("ACQUISITION","RETENTION","APPLICATION","HEREDITY","AUTONOMY")
    exams=receipt.get("maat_exams",{})
    status=receipt.get("survive_status")
    if status=="FAIL" or any(exams.get(k)=="FAIL" for k in required):
        decision="REJECT"
    elif status=="PASS" and all(exams.get(k)=="PASS" for k in required) and receipt.get("maat_status")=="PASS":
        # Even full PASS is insufficient to select a branch without separate candidate-bound
        # source isolation, verified training membership and an atomic promotion writer.
        decision="HOLD_PROMOTION_PROOF"
    else:
        decision="WAIT_FOR_NEW_EVIDENCE"
    return portable.seal({"schema":"janus.evolution.event_gate.r1","source_receipt_sha256":receipt["sha256"],
      "source_run":receipt["independent_run"],"decision":decision,"next_parent":None,
      "launch_training":False,"reason":"NO_NEW_ADMISSIBLE_INDEPENDENT_EXAM_EVIDENCE" if decision=="WAIT_FOR_NEW_EVIDENCE" else "ADMISSION_GATES_NOT_COMPLETE",
      "production_authority":False,"retains_all_branches":True})

def main():
    path=Path("runtime/g68-branches/independent-branch-receipt.json")
    receipt=json.loads(path.read_text())
    decision=evaluate(receipt)
    target=Path("runtime/evolution-controller/decision.json")
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(decision,indent=2,sort_keys=True)+"\n")
    print("EVOLUTION_GATE="+json.dumps(decision,sort_keys=True))
if __name__=="__main__":main()
