"""Read-only TACHYON -> JANUS experience boundary.

A verified R40 intake receipt may be proposed for independent review, never
automatically admitted as a training label. No second core or scheduler.
"""
import json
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
    if not isinstance(receipt.get("registry_path"), str) or not receipt["registry_path"].startswith("data/terminal-adaptive-attention/r40/"):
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
        "status": "PROPOSED_INDEPENDENT_REVIEW",
        "independent_outcome_attested": False,
        "temporal_leakage_excluded": False,
        "sealed_exam_derivatives_excluded": False,
        "training_admitted": False,
        "gradient_updates": 0,
        "promotion_authority": False,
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
