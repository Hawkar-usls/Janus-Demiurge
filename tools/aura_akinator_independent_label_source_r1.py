"""Read-only independent question-outcome admission. No synthetic labels or exam leakage."""
import argparse
import hashlib
import json
from pathlib import Path

def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()

def valid_hash(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)

def assess(observations, sealed_exam, calibration_ids, validation_ids):
    if not isinstance(observations,list) or not isinstance(sealed_exam,list):
        raise ValueError("INVALID_INPUT_SHAPE")
    if not isinstance(calibration_ids,list) or not isinstance(validation_ids,list):
        raise ValueError("INVALID_SPLITS")
    if len(calibration_ids)!=len(set(calibration_ids)) or len(validation_ids)!=len(set(validation_ids)):
        raise ValueError("DUPLICATE_SPLIT_IDS")
    if set(calibration_ids)&set(validation_ids):
        raise ValueError("SPLIT_OVERLAP")
    exam=set(sealed_exam)
    if any(not valid_hash(x) for x in exam):
        raise ValueError("INVALID_EXAM_DIGEST")
    admitted=[]
    rejected=[]
    seen=set()
    for index, row in enumerate(observations):
        reason=None
        if not isinstance(row,dict):
            reason="INVALID_RECORD"
        else:
            ident=row.get("observation_id")
            hashes=[row.get(k) for k in ("question_sha256","predecision_state_sha256","outcome_sha256","source_sha256")]
            lineage=row.get("lineage_sha256")
            if not isinstance(ident,str) or not ident or ident in seen:
                reason="DUPLICATE_OR_MISSING_ID"
            elif not all(valid_hash(h) for h in hashes) or not isinstance(lineage,list) or not lineage or not all(valid_hash(h) for h in lineage):
                reason="MISSING_PROVENANCE"
            elif set(hashes+lineage)&exam:
                reason="SEALED_EXAM_OVERLAP"
            elif not isinstance(row.get("decision_time_utc"),str) or not isinstance(row.get("outcome_time_utc"),str):
                reason="MISSING_TEMPORAL_PROOF"
            elif row["outcome_time_utc"]<=row["decision_time_utc"]:
                reason="NON_CAUSAL_TIME_ORDER"
            elif row.get("independent_attestation") is not True or not valid_hash(row.get("attestor_receipt_sha256")):
                reason="NO_INDEPENDENT_ATTESTATION"
            elif not isinstance(row.get("question_utility"),(int,float)) or isinstance(row.get("question_utility"),bool):
                reason="NO_QUESTION_UTILITY"
            elif not isinstance(row.get("cost_seconds"),(int,float)) or isinstance(row.get("cost_seconds"),bool) or not 0<=row["cost_seconds"]<float("inf"):
                reason="INVALID_COST"
            elif ident not in set(calibration_ids)|set(validation_ids):
                reason="UNASSIGNED_SPLIT"
            elif not valid_hash(row.get("receipt_sha256")) or row["receipt_sha256"]!=sha({k:v for k,v in row.items() if k!="receipt_sha256"}):
                reason="RECEIPT_INTEGRITY"
            if isinstance(ident,str):
                seen.add(ident)
        if reason:
            rejected.append({"index":index,"reason":reason})
        else:
            admitted.append({"observation_id":ident,"split":"calibration" if ident in calibration_ids else "validation"})
    # Hash lists alone cannot prove semantic/derived-data non-overlap or attestor independence.
    # A verified external lineage manifest and independently authenticated attestation are mandatory.
    return {"schema":"janus.cortex.independent_question_labels.r1",
            "status":"HOLD_EXTERNAL_ATTESTATION_AND_DERIVATION_PROOF",
            "submitted":len(observations),"structurally_eligible":len(admitted),
            "admitted_for_calibration":0,"admitted_for_validation":0,
            "rejected":rejected,"eligible_receipts":admitted,
            "calibrated_transition_rows":0,"sealed_exam_used":False,
            "new_gradient_updates":0,"training_authorized":False,
            "allocation_authorized":False,"evidence_authority":False}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--observations",type=Path,default=Path("registry/aura-akinator/independent-question-observations.json"))
    p.add_argument("--sealed-digests",type=Path,default=Path("registry/aura-akinator/sealed-exam-digests.json"))
    p.add_argument("--splits",type=Path,default=Path("registry/aura-akinator/question-label-splits.json"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    # Missing real source files are not replaced with generated fixtures.
    sources=[a.observations,a.sealed_digests,a.splits]
    if not all(x.is_file() for x in sources):
        result={"schema":"janus.cortex.independent_question_labels.r1",
                "status":"HOLD_MISSING_REAL_INDEPENDENT_SOURCES",
                "missing_sources":[str(x) for x in sources if not x.is_file()],
                "admitted_for_calibration":0,"admitted_for_validation":0,
                "new_gradient_updates":0,"training_authorized":False,
                "allocation_authorized":False,"evidence_authority":False}
    else:
        splits=json.loads(a.splits.read_text())
        result=assess(json.loads(a.observations.read_text()),json.loads(a.sealed_digests.read_text()),splits["calibration"],splits["validation"])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\\n")

if __name__=="__main__":
    main()
