"""Read-only TACHYON -> JANUS experience boundary.

A verified R40 intake receipt may be proposed for independent review, never
automatically admitted as a training label. No second core or scheduler.
"""
import json
import re
from pathlib import Path
from janus_model.extensions import temporal_address as t

SCHEMA = "janus.tachyon.terminal_attention.intake.r40.v1"
OUT = "janus.organism.tachyon_experience_bridge.r1"

def propose(receipt):
    if type(receipt) is not dict or not t.verified(receipt):
        raise ValueError("INVALID_SOURCE_RECEIPT")
    if receipt.get("schema") != SCHEMA:
        raise ValueError("WRONG_SOURCE_SCHEMA")
    if receipt.get("training_admission") is not False or receipt.get("authority_delta") != 0:
        raise ValueError("SOURCE_AUTHORITY_ESCALATION")
    for field in ("registry_commit", "writer_head"):
        v = receipt.get(field)
        if type(v) is not str or len(v) != 40 or any(c not in "0123456789abcdef" for c in v):
            raise ValueError("SOURCE_IDENTITY_" + field)
    writer_run = receipt.get("writer_run")
    if not isinstance(writer_run, str) or not re.fullmatch(r"[0-9]{1,20}", writer_run):
        raise ValueError("SOURCE_WRITER_RUN")
    if not isinstance(receipt.get("consumer_run"), str) or not re.fullmatch(r"[0-9]{1,20}", receipt["consumer_run"]):
        raise ValueError("SOURCE_CONSUMER_RUN")
    if not isinstance(receipt.get("registry_path"), str) or not re.fullmatch(r"data/terminal-adaptive-attention/r40/" + re.escape(writer_run) + r"-[0-9]{1,5}\.json", receipt["registry_path"]):
        raise ValueError("SOURCE_PATH")
    if type(receipt.get("observation")) is not dict:
        raise ValueError("NO_OBSERVATION")
    return t.seal({
        "schema": OUT,
        "source_schema": SCHEMA,
        "source_receipt_sha256": receipt["sha256"],
        "source_registry_commit": receipt["registry_commit"],
        "source_registry_path": receipt["registry_path"],
        "source_writer_head": receipt["writer_head"],
        "source_writer_run": receipt["writer_run"],
        "source_consumer_run": receipt["consumer_run"],
        "source_packet_sha256": receipt.get("causal_attention_r53", {}).get("packet_sha256"),
        "status": "PROPOSED_INDEPENDENT_REVIEW",
        "independent_outcome_attested": False,
        "temporal_leakage_excluded": False,
        "sealed_exam_derivatives_excluded": False,
        "training_admitted": False,
        "gradient_updates": 0,
        "promotion_authority": False,
    })

def propose_anchor(result):
    """R2 observation-only bridge; never converts retrospective scores to labels."""
    if type(result) is not dict or not t.verified(result):
        raise ValueError("INVALID_ANCHOR_RECEIPT")
    if result.get("schema") != "janus.tachyon.temporal_anchor.choice.r2.result":
        raise ValueError("WRONG_ANCHOR_SCHEMA")
    if (result.get("status") != "REAL_NATIVE_ANCHOR_METHOD_CHOICE_REVIEW_HOLD"
            or any(result.get(k) is not False for k in ("training_admission","promotion_authority",
                "learning_admitted","targets_exported","independent_maat"))
            or result.get("authority_delta") != 0 or result.get("gradient_updates") != 0
            or result.get("synthetic_rows") != 0 or result.get("maat") != "HOLD"):
        raise ValueError("ANCHOR_AUTHORITY_ESCALATION")
    for key in ("source_sha256","projection_sha256","native_sha256","r2_code_sha256"):
        if not isinstance(result.get(key),str) or not re.fullmatch(r"[a-f0-9]{64}",result[key]):
            raise ValueError("ANCHOR_DIGEST_"+key)
    if not isinstance(result.get("run_id"),str) or not re.fullmatch(r"[0-9]{1,20}",result["run_id"]):
        raise ValueError("ANCHOR_RUN")
    paired=result.get("paired_native_cases")
    scored=result.get("unique_scored_targets")
    if type(paired) is not int or type(scored) is not int or not 0<=paired<=scored:
        raise ValueError("ANCHOR_ACCOUNTING")
    ck=result.get("native_checkpoint_sha256")
    if paired and (not isinstance(ck,str) or not re.fullmatch(r"[a-f0-9]{64}",ck)):
        raise ValueError("ANCHOR_NATIVE_IDENTITY")
    return t.seal({
        "schema": OUT+".temporal_anchor_r2",
        "source_result_sha256":result["sha256"],
        "source_run":result["run_id"],
        "source_checkout_sha":result["checkout_sha"],
        "source_projection_sha256":result["projection_sha256"],
        "source_native_sha256":result["native_sha256"],
        "native_checkpoint_sha256":ck,
        "identity_scope":"ONE_NATIVE_LINEAGE_TACHYON_INTERNAL_ORGAN",
        "status":"PROPOSED_INDEPENDENT_REVIEW" if paired else "HOLD_NO_SCORED_NATIVE_ROUTES",
        "paired_native_cases":paired,"unique_scored_targets":scored,
        "paired_native_route_brier":result.get("paired_native_route_brier"),
        "paired_baseline_brier":result.get("paired_baseline_brier"),
        "independent_outcome_attested":False,
        "temporal_leakage_excluded":False,
        "sealed_exam_derivatives_excluded":False,
        "ocean_training_intake":"REVIEW_ONLY_NOT_ADMITTED",
        "training_admitted":False,"gradient_updates":0,
        "promotion_authority":False,"authority_delta":0,
    })

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not a.source.is_file() or a.source.is_symlink() or a.source.stat().st_size > 2_000_000:
        raise ValueError("SOURCE_FILE_BOUND")
    receipt = json.loads(a.source.read_bytes())
    proposal = propose(receipt)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(proposal, f, sort_keys=True, allow_nan=False)
        f.write("\n")

if __name__ == "__main__":
    main()
