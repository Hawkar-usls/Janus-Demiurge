"""Read-only fail-closed identity join for historical Ocean → Native receipts.

Not a MAAT evaluator. Never loads exam answers, trains or promotes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SHA64 = set("0123456789abcdef")
EXAMS = ("ACQUISITION", "RETENTION", "APPLICATION", "HEREDITY", "AUTONOMY")


def sha(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= SHA64


def load(path):
    raw = Path(path).read_bytes()
    if not raw or len(raw) > 2_000_000:
        raise ValueError("RECEIPT_SIZE")
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("RECEIPT_OBJECT")
    return obj, hashlib.sha256(raw).hexdigest()


def audit(source, candidate, independent):
    """Use only exact, unambiguous SHA256 identities; missing fields are HOLD."""
    reasons = []
    def require(ok, code):
        if not ok:
            reasons.append(code)

    source_id = source.get("sha256")
    plan_id = candidate.get("source_plan_sha256")
    row_id = candidate.get("source_row_sha256")
    candidate_id = candidate.get("candidate_weights_sha256")
    parent_id = candidate.get("parent_sha256")
    require(sha(source_id), "SOURCE_RECEIPT_SHA_MISSING")
    require(sha(plan_id), "TRAINING_PLAN_SHA_MISSING")
    require(sha(row_id), "EXACT_TRAINING_ROW_SHA_MISSING")
    require(sha(candidate_id), "CANDIDATE_SHA_MISSING")
    require(sha(parent_id), "PARENT_SHA_MISSING")
    require(source_id == candidate.get("source_receipt_sha256"),
            "SOURCE_TO_TRAINING_JOIN_MISSING")
    require(independent.get("candidate_sha256") == candidate_id and sha(candidate_id),
            "INDEPENDENT_CANDIDATE_MISMATCH")
    require(independent.get("parent_sha256") == parent_id and sha(parent_id),
            "INDEPENDENT_PARENT_MISMATCH")
    require(candidate.get("cold_readback") is True and candidate.get("weights_changed") is True,
            "HEREDITARY_READBACK_UNVERIFIED")
    require(candidate.get("source_role") == "HISTORICAL_TRAINING_ONLY",
            "SOURCE_ROLE_NOT_TRAINING")
    require(independent.get("source_isolation") == "PASS",
            "EXAM_SOURCE_ISOLATION_UNVERIFIED")
    require(independent.get("survive_status") == "PASS",
            "SURVIVE_NOT_PASS")
    exams = independent.get("maat_exams")
    require(isinstance(exams, dict) and all(exams.get(k) == "PASS" for k in EXAMS),
            "FIVE_MAAT_EXAMS_NOT_PASS")
    require(independent.get("maat_status") == "PASS" and
            independent.get("independent_exam") is True,
            "INDEPENDENT_MAAT_NOT_PASS")
    # This diagnostic never confers authority, even when evidence appears complete.
    return {"schema": "janus.ocean.hereditary_receipt_join.r1",
            "status": "EVIDENCE_JOIN_VERIFIED_REVIEW_ONLY" if not reasons else "HOLD",
            "reasons": reasons, "training_authorized": False,
            "production_promotion": False, "new_scheduler": False,
            "source_receipt_sha256": source_id if sha(source_id) else None,
            "candidate_sha256": candidate_id if sha(candidate_id) else None,
            "parent_sha256": parent_id if sha(parent_id) else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--independent", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    reasons = []
    try:
        source, source_file_sha = load(args.source)
        candidate, candidate_file_sha = load(args.candidate)
        independent, independent_file_sha = load(args.independent)
        report = audit(source, candidate, independent)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        report = {"schema": "janus.ocean.hereditary_receipt_join.r1",
                  "status": "HOLD", "reasons": ["INVALID_OR_MISSING_RECEIPT:" + type(exc).__name__],
                  "training_authorized": False, "production_promotion": False,
                  "new_scheduler": False}
    else:
        report["input_file_sha256"] = {
            "source": source_file_sha, "candidate": candidate_file_sha,
            "independent": independent_file_sha}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
