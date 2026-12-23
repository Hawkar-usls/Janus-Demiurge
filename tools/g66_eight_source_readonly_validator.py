"""Fail-closed, read-only G66 and eight-source admission validator.

Usage: python -m tools.g66_eight_source_readonly_validator --output runtime/g66-audit.json
No gradients, model writes, or training/promotion authority.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path("demiurge/conductor/state/LIVE_EXPERIENCE_INTAKE_R1")
RECEIPT = Path("audit/receipts/g66-r65d-eight-source-readonly-51377320165.json")
STATE = Path("janus_model/state/JANUS_MODEL_STATE.json")
BIRTH_METHOD = "NATIVE_EXISTING_PROFILE"

EXPECTED_G66_RECOVERY_SCHEMA = "janus.native.g66.state_recovery.audit.r1"


def inspect_recovery(recovery, checkpoint):
    """Receipt claims are not proof of independent execution."""
    if recovery.get("g66_checkpoint_sha256") != checkpoint:
        return "FAIL_G66_CHECKPOINT_MISMATCH"
    if recovery.get("schema") != EXPECTED_G66_RECOVERY_SCHEMA:
        return "UNPROVEN_RECOVERY_SCHEMA"
    opt = recovery.get("optimizer", {})
    rng = recovery.get("rng", {})
    if not (opt.get("restored_exactly") is True and opt.get("kind") == "AdamW"
            and rng.get("restored_exactly") is True
            and all(rng.get(k) for k in ("python_state_sha256", "torch_state_sha256", "batch_state_sha256"))):
        return "UNPROVEN_INCOMPLETE_RESTORE_RECEIPT"
    return "REPORTED_EXACT_RESTORE__INDEPENDENT_EXECUTION_UNPROVEN"


def inspect_exam_manifest(exam, roots):
    """Self-declared signature flags are never independent proof."""
    if not isinstance(exam, dict) or not isinstance(exam.get("source_roots"), list):
        return "UNPROVEN_MANIFEST_SCHEMA"
    if len(exam["source_roots"]) != len(set(exam["source_roots"])):
        return "FAIL_EXAM_DUPLICATE_ROOTS"
    if set(roots).intersection(exam["source_roots"]):
        return "FAIL_SOURCE_ROOT_OVERLAP"
    return "UNPROVEN_MANIFEST_PROVENANCE_AND_DERIVATIVE_OVERLAP"



def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def audit_exam_lineage(observations, exam=None):
    """Exact task/derivative IDs and creation-time audit; no heuristic PASS."""
    task_ids = []
    task_signatures = []
    roots = []
    earliest = None
    for source in observations:
        roots.append(source["root"])
        created = source.get("run_metadata", {}).get("created_at")
        if not created or not created.endswith("Z"):
            return {"status": "HOLD_MISSING_SOURCE_TIME"}
        earliest = min(earliest, created) if earliest else created
        for task in source.get("tasks", []):
            task_ids.append(task.get("task_id"))
            task_signatures.append(digest({"input": task.get("input"),
                                           "target_kind": task.get("target_kind")}))
    if len(task_ids) != len(set(task_ids)) or len(task_signatures) != len(set(task_signatures)):
        return {"status": "FAIL_EXACT_TASK_OR_DERIVATIVE_DUPLICATE"}
    if exam is None:
        return {"status": "HOLD_NO_INDEPENDENT_EXAM_LINEAGE",
                "source_task_count": len(task_ids), "source_first_created_at": earliest}
    if not isinstance(exam.get("task_ids"), list) or not isinstance(exam.get("task_signatures"), list):
        return {"status": "HOLD_INCOMPLETE_EXAM_CONTENT_INDEX"}
    if set(task_ids) & set(exam["task_ids"]) or set(task_signatures) & set(exam["task_signatures"]):
        return {"status": "FAIL_EXAM_CONTENT_OR_DERIVATIVE_OVERLAP"}
    if not exam.get("freeze_at_utc") or not exam.get("provenance_receipt_sha256"):
        return {"status": "HOLD_EXAM_TIME_OR_PROVENANCE_MISSING"}
    if not exam["freeze_at_utc"].endswith("Z") or exam["freeze_at_utc"] > earliest:
        return {"status": "FAIL_EXAM_FREEZE_AFTER_SOURCE_CREATION"}
    return {"status": "HOLD_EXTERNAL_EXAM_AUTHORITY_NOT_VERIFIED",
            "source_task_count": len(task_ids)}

def validate(receipt=RECEIPT, source_root=ROOT, state_path=STATE, exam_manifest=None, recovery_receipt=None):
    record = json.loads(Path(receipt).read_text())
    state = json.loads(Path(state_path).read_text())
    observations = []
    for item in record["source_records"]:
        candidate = json.loads((Path(source_root) / "candidates" / (item["root"] + ".json")).read_text())
        identity = candidate["identity"]
        matching = (candidate["root"] == item["root"]
                    and identity["repository"] == item["source_repo"]
                    and identity["run"] == item["run"]
                    and identity["attempt"] == item["attempt"]
                    and identity["head"] == item["head"]
                    and candidate["sha256"] == item["receipt_sha256"])
        if not matching:
            raise ValueError("SOURCE_IDENTITY_MISMATCH:" + item["root"])
        failed = sorted(s["name"] for job in candidate["observed_jobs"]
                        for s in job["steps"] if s["outcome"] == "failure")
        if failed != sorted(item["failed_steps"]):
            raise ValueError("SOURCE_FAILURE_MISMATCH:" + item["root"])
        observations.append(candidate)
    unique_identities = len({(x["identity"]["repository"], x["identity"]["run"],
                             x["identity"]["attempt"]) for x in observations}) == len(observations)
    unique_roots = len({x["root"] for x in observations}) == len(observations)
    # This is an exact fingerprint of observed failure steps, not a semantic
    # equivalence oracle. Even distinct fingerprints cannot prove no duplicates.
    fingerprints = [digest({"workflow": x["identity"]["workflow"],
                            "failed_steps": sorted(s["name"] for j in x["observed_jobs"]
                                                   for s in j["steps"] if s["outcome"] == "failure")})
                    for x in observations]
    exact_failure_signature_duplicates = len(fingerprints) - len(set(fingerprints))
    lineage = audit_exam_lineage(observations)
    exam_status = "UNPROVEN_NO_SEALED_EXAM_MANIFEST"
    if exam_manifest is not None:
        exam = json.loads(Path(exam_manifest).read_text())
        exam_status = inspect_exam_manifest(exam, [x["root"] for x in observations])
        lineage = audit_exam_lineage(observations, exam)
    restoration = "UNPROVEN_NO_EXACT_COLD_RESTORE_EVIDENCE"
    if recovery_receipt is not None:
        recovery = json.loads(Path(recovery_receipt).read_text())
        restoration = inspect_recovery(recovery, state["checkpoint_sha256"])
    method = record["historical_g66"]["birth_method"]
    method_status = ("IDENTITY_MATCH__TRANSFER_UNPROVEN" if method == BIRTH_METHOD
                     and state["checkpoint_sha256"] == record["historical_g66"]["checkpoint_sha256"]
                     else "FAIL_METHOD_OR_PARENT_MISMATCH")
    return {
        "schema": "janus.g66.eight_source.executable_readonly.v1",
        "status": "METHOD_ADMISSION_HOLD",
        "source_count": len(observations),
        "source_identity_match": unique_identities and unique_roots,
        "exact_failure_signature_duplicates": exact_failure_signature_duplicates,
        "semantic_duplicates": "UNPROVEN",
        "sealed_exam_isolation": exam_status,
        "exam_lineage": lineage,
        "historical_method": method,
        "method_identity": method_status,
        "adamw_rng_restoration": restoration,
        "training_authority": False, "promotion_authority": False,
        "gradient_updates": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    parser.add_argument("--exam-manifest")
    parser.add_argument("--recovery-receipt")
    args = parser.parse_args()
    result = validate(exam_manifest=args.exam_manifest, recovery_receipt=args.recovery_receipt)
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        target = Path(args.output).resolve()
        protected = [ROOT.resolve(), RECEIPT.resolve(), STATE.resolve()]
        if target in protected or any(parent == target for parent in protected):
            raise ValueError("PROTECTED_OUTPUT")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
