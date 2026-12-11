"""RIVER R1.2: read-only audit of original native training receipts.

No synthetic rows, no learning/promotion authority. Keep heterogeneous exams
separate and retain negative experience by source SHA and receipt digest.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

SHA = re.compile(r"^[0-9a-f]{64}$")
RUN = re.compile(r"training-(\d+)\.json")

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def finite(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0

def audit(root):
    root = Path(root)
    state_raw = (root / "janus_model/state/JANUS_MODEL_STATE.json").read_bytes()
    state = json.loads(state_raw)
    if state.get("schema") != "janus.model.state.v1":
        raise ValueError("MODEL_STATE_SCHEMA")
    rows, unknown = [], []
    paths = sorted((root / "janus_model/receipts").glob("training-*.json"))
    for p in paths:
        m = RUN.fullmatch(p.name)
        if not m:
            unknown.append({"path": p.name, "reason": "UNKNOWN_RUN_ID"})
            continue
        try:
            raw = p.read_bytes()
            if len(raw) > 2_000_000:
                raise ValueError("RECEIPT_BOUND")
            d = json.loads(raw)
            if d.get("schema") not in ("janus.model.training_receipt.v1", "janus.model.training_receipt.v2"):
                raise ValueError("RECEIPT_SCHEMA")
            if d.get("status") not in ("PROMOTED", "REJECTED"):
                raise ValueError("RECEIPT_STATUS")
            row = {"run_id": m[1], "receipt_sha256": digest(raw), "receipt_schema": d["schema"]}
            for k in ("status", "promotion_reason", "source_commit", "source_digest",
                      "parent_checkpoint_sha256", "anchor_sha256",
                      "evaluation_contract_sha256", "training_mode", "steps",
                      "training_seed", "registry_source_digest", "candidate_checkpoint_sha256"):
                row[k] = d.get(k)
            config = d.get("config")
            row["config"] = config if isinstance(config, dict) else None
            row["evaluation_scope"] = ("DECLARED_CONTRACT" if isinstance(row["evaluation_contract_sha256"], str) and SHA.fullmatch(row["evaluation_contract_sha256"]) else "LEGACY_CONTRACT_UNKNOWN")
            for k in ("candidate_eval_loss", "incumbent_eval_loss",
                      "candidate_anchor_eval_loss", "incumbent_anchor_eval_loss",
                      "final_train_loss", "mean_last_20_train_loss"):
                row[k] = d[k] if finite(d.get(k)) else None
            for exam, a, b in (
                ("adaptive", "candidate_eval_loss", "incumbent_eval_loss"),
                ("anchor", "candidate_anchor_eval_loss", "incumbent_anchor_eval_loss")):
                row[exam + "_delta"] = row[a] - row[b] if row[a] is not None and row[b] is not None else None
            rows.append(row)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            unknown.append({"path": p.name, "reason": str(exc) if isinstance(exc, ValueError) and str(exc) in {"RECEIPT_BOUND", "RECEIPT_SCHEMA", "RECEIPT_STATUS"} else type(exc).__name__})
    counts = Counter(r["status"] for r in rows)
    rejected = [r for r in rows if r["status"] == "REJECTED"]
    reasons = Counter(r["promotion_reason"] if isinstance(r["promotion_reason"], str)
                      else "UNKNOWN" for r in rejected)
    current = state.get("checkpoint_sha256")
    cohort = [r for r in rejected if r["parent_checkpoint_sha256"] == current]
    joint = Counter()
    for r in cohort:
        a, b = r["adaptive_delta"], r["anchor_delta"]
        if a is None or b is None:
            joint["UNKNOWN"] += 1
        elif a > 0 and b > 0:
            joint["BOTH_WORSE"] += 1
        elif a <= 0 and b <= 0:
            joint["NEITHER_WORSE"] += 1
        else:
            joint["MIXED"] += 1
    expected = {"PROMOTED": state.get("promotion_count"), "REJECTED": state.get("rejection_count")}
    matched = (not unknown and len(rows) == state.get("attempt_count")
               and all(type(v) is int and counts[k] == v for k, v in expected.items()))
    return {"schema": "janus.river.native_rejection_audit.r12.v1",
            "status": "RECEIPT_COUNT_RECONCILED" if matched else "HOLD_RECEIPT_COVERAGE",
            "state_sha256": digest(state_raw), "current_parent_sha256": current,
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "files_seen": len(paths), "valid_receipts": len(rows),
            "counts": dict(counts), "state_counts": expected, "unknown": unknown,
            "receipt_schema_counts": dict(Counter(r["receipt_schema"] for r in rows)),
            "evaluation_scope_counts": dict(Counter(r["evaluation_scope"] for r in rows)),
            "rejection_reasons": dict(reasons), "current_parent_rejections": len(cohort),
            "current_parent_paired_direction": dict(joint),
            "interpretation": "WITHIN_RECEIPT_PAIRED_DIRECTIONS_ONLY_NOT_POOLED_LOSS",
            "negative_experience": rejected,
            "training_label_admitted": False, "promotion_authority": False,
            "authority_delta": 0, "gs_delta": 0}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    report = audit(Path.cwd())
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("negative_experience", "unknown")}, sort_keys=True))
    if report["status"] != "RECEIPT_COUNT_RECONCILED":
        raise SystemExit(3)

if __name__ == "__main__":
    main()
