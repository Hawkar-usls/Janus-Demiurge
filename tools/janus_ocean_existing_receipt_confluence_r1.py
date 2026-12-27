"""Ocean confluence of existing JANUS receipts: read-only, fail-closed, no learning."""
import argparse
import hashlib
import json
from pathlib import Path

ROLES = ("river_confluence", "ocean_registry_bridge", "generation_controller",
         "native_anchor", "survive", "independent_maat", "native_context_shadow")
LIMIT = 2_000_000


def context_shadow_metadata(obj):
    """Admit only the exact observation-only Strong Arms adaptive preflight role."""
    expected = [("BASELINE", 0)] + [(m, p) for p in (1, 2) for m in ("FORWARD", "BACKWARD", "ADAPTIVE")]
    cases = obj.get("cases")
    checkpoint = obj.get("checkpoint_sha256")
    isolation = obj.get("isolation")
    if (obj.get("schema") != "janus.strong_arms.adaptive_context_preflight.v1"
            or obj.get("status") != "SHADOW_VERIFIED_EXPERIMENT_HOLD"
            or not isinstance(checkpoint, str) or len(checkpoint) != 64
            or any(ch not in "0123456789abcdef" for ch in checkpoint)
            or obj.get("checkpoint_config_verified") is not True
            or obj.get("shadow_secondary_truncation") is not False
            or obj.get("exam_commitment_metadata_only") is not True
            or obj.get("source_admitted") is not False or obj.get("training") is not False
            or obj.get("model_invocations_for_exam") != 0 or obj.get("learning_gain") is not None
            or obj.get("maat") != "HOLD" or obj.get("survive") != "NOT_RUN"
            or not isinstance(isolation, dict) or isolation.get("admission_allowed") is not False
            or isolation.get("status") != "HOLD_STATIC_BOUNDARY_ONLY"
            or isolation.get("private_exam_archive_read_by_this_program") is not False
            or not isinstance(cases, list) or any(not isinstance(c, dict) for c in cases)
            or [(c.get("mode"), c.get("budget_percent")) for c in cases] != expected
            or any(c.get("status") != "HOLD_NOT_EXECUTED" or c.get("model_invocations") != 0
                   or c.get("score") is not None for c in cases)):
        raise ValueError("NATIVE_CONTEXT_SHADOW_AUTHORITY_OR_IDENTITY_HOLD")
    canonical = json.dumps(obj, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {"checkpoint_sha256": checkpoint, "source_content_sha256": hashlib.sha256(canonical).hexdigest(),
            "maat_status": "HOLD", "survive_status": "NOT_RUN", "candidate_sha256": None,
            "training_admitted": False, "shadow_observation": True}


def collect(inputs):
    records = []
    for role, path in inputs:
        if role not in ROLES:
            raise ValueError("UNKNOWN_ROLE")
        p = Path(path)
        raw = p.read_bytes()
        if not raw or len(raw) > LIMIT:
            raise ValueError("RECEIPT_SIZE")
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("RECEIPT_OBJECT")
        record = {"role": role, "path": str(p),
                  "bytes_sha256": hashlib.sha256(raw).hexdigest(),
                  "source_schema": obj.get("schema"),
                  "reported_status": obj.get("status", obj.get("decision", obj.get("maat_status", "UNKNOWN"))),
                  "survive_status": obj.get("survive_status"),
                  "maat_status": obj.get("maat_status"),
                  "candidate_sha256": obj.get("candidate_sha256")}
        if role == "native_context_shadow":
            record.update(context_shadow_metadata(obj))
        records.append(record)
    return {"schema": "janus.ocean.existing_receipt_confluence.r1",
            "status": "OBSERVATION_ONLY", "sources": records,
            "source_count": len(records), "training_authorized": False,
            "promotion_authority": False, "new_scheduler": False,
            "independent_exam": False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--receipt", nargs=2, action="append", metavar=("ROLE", "PATH"),
                   required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    result = collect(args.receipt)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
