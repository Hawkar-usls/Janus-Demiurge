"""Strong Arms adaptive capacity preflight from pinned public metadata only.

No exam archive, questions, labels, raw observation archive, model generation,
training or MAAT/Survive approval. A finite separate R2 shadow is not admission.
"""
import argparse
import hashlib
import json
from pathlib import Path

from janus_model.hrain_memory_cortex import canonical_hash, sha256
from janus_model.native_context_candidate_r2 import adaptive_window_plan, MAX_ADAPTIVE_CONTEXT

PUBLIC_RECEIPT_BLOB = "083cdaaa2a51bd5674f33203c05caad5d85ebf7f"
PUBLIC_RECEIPT_COMMIT = "68db034a8f336a3d93b4dfb05df13097e6998fb6"

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def audit(meta_path, shadow_path):
    raw=meta_path.read_bytes()
    git_blob=hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()
    require(git_blob==PUBLIC_RECEIPT_BLOB,"PINNED_PUBLIC_METADATA_BLOB_MISMATCH")
    prior=json.loads(raw)
    require(prior["schema"]=="janus.strong_arms.pao_quarantine_and_budget_preflight.v1","PRIOR_SCHEMA")
    exam=prior["sealed_exam"]
    fit=prior["examiner_feasibility"]
    require(exam["storage_access_isolation_verified"] is False and exam["semantic_overlap_verified"] is False
            and exam["model_prior_knowledge_audit"]=="HOLD" and prior["source_admitted"] is False,"BOUNDARY_STATE_CHANGED_REQUIRE_NEW_REVIEW")
    require(fit["question_count"]==8 and fit["questions_fitting_with_bos"]==0 and fit["exam_changed"] is False,
            "FROZEN_EXAM_METADATA_CHANGED")
    shadow_raw=shadow_path.read_bytes()
    s=json.loads(shadow_raw)
    require(s["receipt_sha256"]==canonical_hash({k:v for k,v in s.items() if k!="receipt_sha256"}),"SHADOW_DIGEST")
    require(s["status"]=="ADAPTIVE_SHADOW_FORWARD_PASS_NOT_QUALITY_PROOF" and s["checkpoint_config_verified"] is True
            and s["checkpoint_bytes_unchanged"] is True and s["canonical_state_bytes_unchanged"] is True
            and s["parent_weights_equal"] is True and s["rng_unchanged"] is True and s["secondary_truncation"] is False
            and s["model_generation_executed"] is False and s["model_weights_promoted"] is False
            and s["model_answer_quality_verified"] is False and s["candidate_training_completed"] is False,"SHADOW_AUTHORITY_OR_INTEGRITY")
    require(s["checkpoint_sha256"]==prior["budget_preflight"]["actual_checkpoint_sha256"],"CHECKPOINT_CHANGED_RECHECK_PRIOR")
    context=s["plan"]["admitted_checkpoint_context_tokens"]
    question_upper=fit["max_question_text_utf8_bytes"]
    rows=prior["budget_preflight"]["cases"]
    expected=[("BASELINE",0)]+[(mode,pct) for pct in (1,2) for mode in ("FORWARD","BACKWARD","ADAPTIVE")]
    require([(r["mode"],r["budget_percent"]) for r in rows]==expected,"CASE_IDENTITY")
    cases=[]
    for row in rows:
        require(row["state"]=="HOLD_NOT_EXECUTED" and row["model_invocations"]==0 and row["score"] is None,"HISTORICAL_EXECUTION_UNEXPECTED")
        nominal=row["raw_candidate_nominal_bytes"]
        # These are optimistic byte lower bounds for carrying the longest
        # frozen question with the nominal raw evidence, NOT actual input:
        # formatting, time metadata, separators and output allowance omitted.
        p=adaptive_window_plan(1+question_upper+nominal,context, max_context=MAX_ADAPTIVE_CONTEXT)
        cases.append({"mode":row["mode"],"budget_percent":row["budget_percent"],
            "nominal_unadmitted_evidence_bytes":nominal,
            "longest_question_bytes":question_upper,"optimistic_context_lower_bound":p,
            "exact_serialized_prompt_available":False,"status":"HOLD_NOT_EXECUTED",
            "model_invocations":0,"score":None,"reasons":["CORPUS_NOT_INDEPENDENTLY_ADMITTED",
            "SEALED_EXAM_STORAGE_ACCESS_AND_SEMANTIC_OVERLAP_UNVERIFIED",
            "EXACT_SERIALIZED_PROMPT_AND_OUTPUT_RESERVE_UNVERIFIED",
            "SHADOW_IS_NOT_ADMITTED_NATIVE_CAPACITY"]+ (["CAUSAL_ADAPTIVE_POLICY_UNVERIFIED"] if row["mode"]=="ADAPTIVE" else [])})
    return {"schema":"janus.strong_arms.adaptive_context_preflight.v1","status":"SHADOW_VERIFIED_EXPERIMENT_HOLD",
            "source_public_receipt_commit":PUBLIC_RECEIPT_COMMIT,"source_public_receipt_blob":git_blob,
            "source_public_receipt_sha256":sha256(raw),"shadow_receipt_sha256":sha256(shadow_raw),
            "checkpoint_sha256":s["checkpoint_sha256"],"checkpoint_config_verified":True,
            "admitted_context_tokens":context,"admitted_max_prompt_bytes_before_formatting":context-1,
            "measured_shadow_context_tokens":s["plan"]["selected_context_tokens"],
            "measured_shadow_max_prompt_bytes_before_formatting":s["plan"]["selected_candidate_max_prompt_bytes_before_formatting"],
            "measured_shadow_model_input_bytes":s["model_input_bytes"],"measured_shadow_source_packet_bytes":s["source_packet_bytes"],
            "measured_shadow_upstream_excerpt_truncated_count":s["upstream_r1_excerpt_truncated_count"],
            "shadow_secondary_truncation":False,"exam_commitment_metadata_only":True,
            "isolation":{"status":"HOLD_STATIC_BOUNDARY_ONLY","exact_public_metadata_pin_verified":True,
                         "private_exam_archive_read_by_this_program":False,"negative_access_test_executed":False,
                         "independent_security_principal_verified":False,"semantic_overlap_verified":False,
                         "prior_exposure_verified":False,"admission_allowed":False},
            "cases":cases,"source_admitted":False,"model_invocations_for_exam":0,"training":False,
            "learning_gain":None,"maat":"HOLD","survive":"NOT_RUN"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--public-metadata",type=Path,required=True)
    p.add_argument("--shadow",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    report=audit(a.public_metadata,a.shadow)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,sort_keys=True)
        f.write("\n")
    print("STRONG_ARMS_ADAPTIVE_CONTEXT_PREFLIGHT="+json.dumps(report,separators=(",",":")))

if __name__=="__main__":
    main()
