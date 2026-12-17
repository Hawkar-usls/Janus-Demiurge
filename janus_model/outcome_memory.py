from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

MEMORY_SCHEMA = "janus.verified_outcome_memory.v1"
PROPOSAL_SCHEMA = "janus.patch_proposal.v1"
RECEIPT_SCHEMA = "janus.module_actuator.receipt.v1"
MAX_RECORDS = 64
PRIOR_CAP_NLL = 0.01
REPO_RE = re.compile(r"^Hawkar-usls/[A-Za-z0-9_.-]+$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sealed_proposal_bytes(obj: dict) -> bytes:
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _record_sha(record: dict) -> str:
    body = dict(record)
    body.pop("record_sha256", None)
    return sha256_bytes(canonical_bytes(body))


def _git(checkout: Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", "-C", str(checkout), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"JANUS_OUTCOME_GIT_REJECTED:{args[0] if args else 'UNKNOWN'}")
    return proc.stdout.strip()


def _git_bytes(checkout: Path, spec: str) -> bytes | None:
    proc = subprocess.run(
        ["git", "-C", str(checkout), "show", spec],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _validate_previous(path: Path | None) -> list[dict]:
    if path is None or not path.is_file():
        return []
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("schema") != MEMORY_SCHEMA or obj.get("status") != "VERIFIED_OUTCOME_MEMORY_READY":
        raise RuntimeError("JANUS_OUTCOME_PREVIOUS_MEMORY_SCHEMA_REJECTED")
    policy = obj.get("policy") or {}
    if policy.get("silence_is_negative_evidence") is not False:
        raise RuntimeError("JANUS_OUTCOME_SILENCE_FIREWALL_REJECTED")
    if policy.get("only_target_local_verify_pass_is_positive_feedback") is not True:
        raise RuntimeError("JANUS_OUTCOME_VERIFIER_FIREWALL_REJECTED")
    if policy.get("native_model_selected_required_for_training_prior") is not True:
        raise RuntimeError("JANUS_OUTCOME_NATIVE_SELECTION_FIREWALL_REJECTED")
    if policy.get("feedback_grants_mutation_authority") is not False:
        raise RuntimeError("JANUS_OUTCOME_AUTHORITY_FIREWALL_REJECTED")
    records = obj.get("records")
    if not isinstance(records, list) or len(records) > MAX_RECORDS:
        raise RuntimeError("JANUS_OUTCOME_PREVIOUS_RECORDS_REJECTED")
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            raise RuntimeError("JANUS_OUTCOME_PREVIOUS_RECORD_OBJECT_REQUIRED")
        proposal_id = record.get("proposal_id")
        if not isinstance(proposal_id, str) or not proposal_id or proposal_id in seen:
            raise RuntimeError("JANUS_OUTCOME_PREVIOUS_PROPOSAL_ID_REJECTED")
        seen.add(proposal_id)
        if record.get("record_sha256") != _record_sha(record):
            raise RuntimeError(f"JANUS_OUTCOME_PREVIOUS_RECORD_HASH_REJECTED:{proposal_id}")
        if record.get("status") != "VERIFY_PASS" or record.get("terminal_authority") != "TARGET_LOCAL_VERIFIER":
            raise RuntimeError(f"JANUS_OUTCOME_PREVIOUS_VERIFIER_REJECTED:{proposal_id}")
        if record.get("autonomous_merge") is not False or record.get("main_mutated") is not False:
            raise RuntimeError(f"JANUS_OUTCOME_PREVIOUS_MUTATION_FIREWALL_REJECTED:{proposal_id}")
        if record.get("training_eligible") is True and record.get("native_model_selected") is not True:
            raise RuntimeError(f"JANUS_OUTCOME_PREVIOUS_TRAINING_SOURCE_REJECTED:{proposal_id}")
    return [dict(r) for r in records]


def _load_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise RuntimeError(f"JANUS_OUTCOME_JSON_OBJECT_REQUIRED:{path}")
    return obj


def _validate_checkout_lineage(checkout: Path, proposal: dict, receipt: dict, branch_head: str) -> dict:
    proposal_id = proposal["proposal_id"]
    base_commit = (proposal.get("target") or {}).get("expected_target_commit")
    patch_commit = receipt.get("patch_commit")
    if not isinstance(base_commit, str) or not HEX40_RE.fullmatch(base_commit):
        raise RuntimeError(f"JANUS_OUTCOME_LINEAGE_BASE_REJECTED:{proposal_id}")
    if not isinstance(patch_commit, str) or not HEX40_RE.fullmatch(patch_commit):
        raise RuntimeError(f"JANUS_OUTCOME_LINEAGE_PATCH_REJECTED:{proposal_id}")
    if not HEX40_RE.fullmatch(branch_head):
        raise RuntimeError(f"JANUS_OUTCOME_LINEAGE_HEAD_REJECTED:{proposal_id}")

    patch_parents = _git(checkout, "show", "-s", "--format=%P", patch_commit).split()
    if patch_parents != [base_commit]:
        raise RuntimeError(f"JANUS_OUTCOME_PATCH_PARENT_REJECTED:{proposal_id}")
    head_parents = _git(checkout, "show", "-s", "--format=%P", branch_head).split()
    if head_parents != [patch_commit]:
        raise RuntimeError(f"JANUS_OUTCOME_RECEIPT_PARENT_REJECTED:{proposal_id}")

    proposal_files = proposal.get("files")
    if not isinstance(proposal_files, list) or not proposal_files:
        raise RuntimeError(f"JANUS_OUTCOME_PROPOSAL_FILES_REJECTED:{proposal_id}")
    expected_paths: list[str] = []
    for row in proposal_files:
        if not isinstance(row, dict):
            raise RuntimeError(f"JANUS_OUTCOME_PROPOSAL_FILE_OBJECT_REJECTED:{proposal_id}")
        path = row.get("path")
        content = row.get("content_utf8")
        if not isinstance(path, str) or not path or path.startswith("/") or ".." in Path(path).parts:
            raise RuntimeError(f"JANUS_OUTCOME_PROPOSAL_PATH_REJECTED:{proposal_id}")
        if not isinstance(content, str):
            raise RuntimeError(f"JANUS_OUTCOME_PROPOSAL_CONTENT_REJECTED:{proposal_id}:{path}")
        expected_paths.append(path)
        patched = _git_bytes(checkout, f"{patch_commit}:{path}")
        if patched is None or patched != content.encode("utf-8"):
            raise RuntimeError(f"JANUS_OUTCOME_PATCH_CONTENT_REJECTED:{proposal_id}:{path}")
        expected_before = row.get("expected_before_sha256")
        before = _git_bytes(checkout, f"{base_commit}:{path}")
        if expected_before is None:
            if before is not None:
                raise RuntimeError(f"JANUS_OUTCOME_UNEXPECTED_PREEXISTING_PATH:{proposal_id}:{path}")
        else:
            if not isinstance(expected_before, str) or len(expected_before) != 64:
                raise RuntimeError(f"JANUS_OUTCOME_BEFORE_HASH_SHAPE_REJECTED:{proposal_id}:{path}")
            if before is None or sha256_bytes(before) != expected_before:
                raise RuntimeError(f"JANUS_OUTCOME_BEFORE_HASH_REJECTED:{proposal_id}:{path}")

    if len(set(expected_paths)) != len(expected_paths):
        raise RuntimeError(f"JANUS_OUTCOME_DUPLICATE_PROPOSAL_PATH_REJECTED:{proposal_id}")
    changed_paths = [
        x for x in _git(checkout, "diff-tree", "--no-commit-id", "--name-only", "-r", patch_commit).splitlines() if x
    ]
    if sorted(changed_paths) != sorted(expected_paths):
        raise RuntimeError(f"JANUS_OUTCOME_PATCH_DIFF_SCOPE_REJECTED:{proposal_id}")

    raw = _git(checkout, "diff-tree", "--no-commit-id", "--raw", "-r", patch_commit)
    for line in raw.splitlines():
        if not line:
            continue
        meta = line.split("\t", 1)[0].split()
        if len(meta) >= 2 and (meta[0].lstrip(":") == "160000" or meta[1] == "160000"):
            raise RuntimeError(f"JANUS_OUTCOME_GITLINK_REJECTED:{proposal_id}")

    receipt_path = f".janus/receipts/{proposal_id}.json"
    receipt_changed = [
        x for x in _git(checkout, "diff-tree", "--no-commit-id", "--name-only", "-r", branch_head).splitlines() if x
    ]
    if receipt_changed != [receipt_path]:
        raise RuntimeError(f"JANUS_OUTCOME_RECEIPT_DIFF_SCOPE_REJECTED:{proposal_id}")
    head_receipt = _git_bytes(checkout, f"{branch_head}:{receipt_path}")
    if head_receipt is None:
        raise RuntimeError(f"JANUS_OUTCOME_RECEIPT_TREE_MISSING:{proposal_id}")
    try:
        head_receipt_obj = json.loads(head_receipt)
    except Exception as exc:
        raise RuntimeError(f"JANUS_OUTCOME_RECEIPT_TREE_JSON_REJECTED:{proposal_id}") from exc
    if canonical_bytes(head_receipt_obj) != canonical_bytes(receipt):
        raise RuntimeError(f"JANUS_OUTCOME_RECEIPT_TREE_CONTENT_REJECTED:{proposal_id}")

    return {
        "patch_diff_exact": True,
        "patch_parent_exact": True,
        "receipt_parent_exact": True,
        "receipt_diff_exact": True,
        "gitlink_count": 0,
        "proposal_file_count": len(expected_paths),
    }


def validate_pair(
    proposal_path: Path,
    receipt_path: Path,
    branch_head: str,
    run_id: str,
    checkout: Path | None = None,
) -> dict:
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    if proposal.get("schema") != PROPOSAL_SCHEMA or proposal.get("status") != "PROPOSED":
        raise RuntimeError("JANUS_OUTCOME_PROPOSAL_SCHEMA_REJECTED")
    if proposal.get("create_only") is not True or proposal.get("risk_lane") != "LOW":
        raise RuntimeError("JANUS_OUTCOME_PROPOSAL_BOUNDARY_REJECTED")
    proposal_id = proposal.get("proposal_id")
    decision_id = proposal.get("decision_id")
    if not isinstance(proposal_id, str) or not proposal_id or not isinstance(decision_id, str) or not decision_id:
        raise RuntimeError("JANUS_OUTCOME_PROPOSAL_IDENTITY_REJECTED")
    target = proposal.get("target") or {}
    repository = target.get("repository")
    expected_commit = target.get("expected_target_commit")
    verification_profile = proposal.get("verification_profile")
    if not isinstance(repository, str) or not REPO_RE.fullmatch(repository):
        raise RuntimeError(f"JANUS_OUTCOME_TARGET_REPOSITORY_REJECTED:{proposal_id}")
    if not isinstance(expected_commit, str) or not HEX40_RE.fullmatch(expected_commit):
        raise RuntimeError(f"JANUS_OUTCOME_TARGET_COMMIT_REJECTED:{proposal_id}")
    if not isinstance(verification_profile, str) or not verification_profile:
        raise RuntimeError(f"JANUS_OUTCOME_VERIFICATION_PROFILE_REJECTED:{proposal_id}")

    if receipt.get("schema") != RECEIPT_SCHEMA or receipt.get("status") != "VERIFY_PASS":
        raise RuntimeError(f"JANUS_OUTCOME_RECEIPT_SCHEMA_REJECTED:{proposal_id}")
    if receipt.get("proposal_id") != proposal_id or receipt.get("target_repository") != repository:
        raise RuntimeError(f"JANUS_OUTCOME_RECEIPT_IDENTITY_REJECTED:{proposal_id}")
    if receipt.get("base_commit") != expected_commit:
        raise RuntimeError(f"JANUS_OUTCOME_RECEIPT_BASE_REJECTED:{proposal_id}")
    expected_branch = f"janus-self/{proposal_id}"
    if receipt.get("branch") != expected_branch:
        raise RuntimeError(f"JANUS_OUTCOME_RECEIPT_BRANCH_REJECTED:{proposal_id}")
    if receipt.get("verification_profile") != verification_profile:
        raise RuntimeError(f"JANUS_OUTCOME_RECEIPT_PROFILE_REJECTED:{proposal_id}")
    proposal_seal_sha = sha256_bytes(sealed_proposal_bytes(proposal))
    if receipt.get("proposal_sha256") != proposal_seal_sha:
        raise RuntimeError(f"JANUS_OUTCOME_RECEIPT_PROPOSAL_HASH_REJECTED:{proposal_id}")
    if receipt.get("terminal_authority") != "TARGET_LOCAL_VERIFIER":
        raise RuntimeError(f"JANUS_OUTCOME_TERMINAL_AUTHORITY_REJECTED:{proposal_id}")
    if receipt.get("autonomous_merge") is not False or receipt.get("main_mutated") is not False:
        raise RuntimeError(f"JANUS_OUTCOME_MUTATION_FIREWALL_REJECTED:{proposal_id}")
    patch_commit = receipt.get("patch_commit")
    if not isinstance(patch_commit, str) or not HEX40_RE.fullmatch(patch_commit):
        raise RuntimeError(f"JANUS_OUTCOME_PATCH_COMMIT_REJECTED:{proposal_id}")
    if not HEX40_RE.fullmatch(branch_head):
        raise RuntimeError(f"JANUS_OUTCOME_BRANCH_HEAD_REJECTED:{proposal_id}")

    lineage = None
    if checkout is not None:
        lineage = _validate_checkout_lineage(checkout, proposal, receipt, branch_head)

    native_selected = proposal.get("native_model_selected") is True
    training_eligible = native_selected and proposal.get("proposal_class") != "BOOTSTRAP_ACTUATOR_CANARY" and lineage is not None
    record = {
        "outcome_id": "jout-" + sha256_bytes(canonical_bytes({
            "proposal_sha256": proposal_seal_sha,
            "receipt_sha256": sha256_bytes(receipt_raw),
            "branch_head": branch_head,
        }))[:24],
        "proposal_id": proposal_id,
        "decision_id": decision_id,
        "status": "VERIFY_PASS",
        "target_repository": repository,
        "base_commit": expected_commit,
        "patch_commit": patch_commit,
        "branch": expected_branch,
        "branch_head": branch_head,
        "verification_profile": verification_profile,
        "proposal_sha256": proposal_seal_sha,
        "receipt_sha256": sha256_bytes(receipt_raw),
        "terminal_authority": "TARGET_LOCAL_VERIFIER",
        "autonomous_merge": False,
        "main_mutated": False,
        "native_model_selected": native_selected,
        "proposal_class": proposal.get("proposal_class"),
        "lineage_verified": lineage is not None,
        "lineage": lineage,
        "training_eligible": training_eligible,
        "positive_feedback": training_eligible,
        "first_seen_run_id": run_id,
        "truth_claim": False,
        "mutation_authority_granted": False,
    }
    record["record_sha256"] = _record_sha(record)
    return record


def _clone_exact_branch(repository: str, branch: str, destination: Path) -> tuple[bool, str | None]:
    if destination.exists():
        shutil.rmtree(destination)
    cmd = [
        "git", "clone", "--quiet", "--depth", "4", "--single-branch", "--branch", branch,
        f"https://github.com/{repository}.git", str(destination),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        return False, None
    head = _git(destination, "rev-parse", "HEAD")
    return True, head


def _reason_code(exc: Exception) -> str:
    text = str(exc).split(":", 1)[0]
    return text if text.startswith("JANUS_OUTCOME_") else "JANUS_OUTCOME_PROVENANCE_REJECTED"


def collect(self_memory_root: Path, previous: Path | None, run_id: str, max_records: int = MAX_RECORDS) -> tuple[dict, dict]:
    if max_records < 1 or max_records > MAX_RECORDS:
        raise RuntimeError("JANUS_OUTCOME_MAX_RECORDS_REJECTED")
    proposals_root = self_memory_root / "JANUS" / "PATCHES" / "PROPOSALS"
    if not proposals_root.is_dir():
        raise RuntimeError("JANUS_OUTCOME_PROPOSALS_ROOT_MISSING")
    old_records = _validate_previous(previous)
    records_by_id = {r["proposal_id"]: r for r in old_records}
    observed = 0
    unavailable = 0
    unavailable_details: list[dict] = []
    rejected_provenance: list[dict] = []
    new_records = 0
    new_training_eligible = 0
    # Diagnostic only: remote references are never training evidence.
    remote_heads: dict[str, set[str] | None] = {}

    with tempfile.TemporaryDirectory(prefix="janus-outcome-") as tmp:
        temp_root = Path(tmp)
        for proposal_path in sorted(proposals_root.glob("*.json")):
            proposal = _load_json(proposal_path)
            if proposal.get("schema") != PROPOSAL_SCHEMA or proposal.get("status") != "PROPOSED":
                continue
            proposal_id = proposal.get("proposal_id")
            target = proposal.get("target") or {}
            repository = target.get("repository")
            if not isinstance(proposal_id, str) or not proposal_id:
                raise RuntimeError(f"JANUS_OUTCOME_PROPOSAL_ID_REJECTED:{proposal_path.name}")
            if not isinstance(repository, str) or not REPO_RE.fullmatch(repository):
                raise RuntimeError(f"JANUS_OUTCOME_REPOSITORY_REJECTED:{proposal_id}")
            branch = f"janus-self/{proposal_id}"
            checkout = temp_root / sha256_bytes(repository.encode("utf-8"))[:12] / proposal_id
            ok, head = _clone_exact_branch(repository, branch, checkout)
            if not ok or head is None:
                unavailable += 1
                if repository not in remote_heads:
                    probe = subprocess.run(
                        ["git", "ls-remote", "--heads", f"https://github.com/{repository}.git"],
                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=30,
                    )
                    remote_heads[repository] = (
                        {line.split("refs/heads/", 1)[1] for line in probe.stdout.splitlines()
                         if "refs/heads/" in line}
                        if probe.returncode == 0 else None
                    )
                heads = remote_heads[repository]
                reason = ("BRANCH_NOT_PRESENT_IN_REMOTE_REFS" if heads is not None and branch not in heads
                          else "BRANCH_CLONE_FAILED_DESPITE_REMOTE_REF" if heads is not None
                          else "BRANCH_REMOTE_ACCESS_UNVERIFIED")
                unavailable_details.append({"proposal_id": proposal_id, "target_repository": repository, "branch": branch, "reason": reason, "training_eligible": False})
                continue
            receipt_path = checkout / ".janus" / "receipts" / f"{proposal_id}.json"
            if not receipt_path.is_file():
                unavailable += 1
                unavailable_details.append({"proposal_id": proposal_id, "target_repository": repository, "branch": branch, "reason": "TARGET_LOCAL_RECEIPT_MISSING", "training_eligible": False})
                continue
            try:
                record = validate_pair(proposal_path, receipt_path, head, run_id, checkout=checkout)
            except RuntimeError as exc:
                records_by_id.pop(proposal_id, None)
                rejected_provenance.append({"proposal_id": proposal_id, "reason": _reason_code(exc)})
                continue
            observed += 1
            existing = records_by_id.get(proposal_id)
            if existing is None:
                records_by_id[proposal_id] = record
                new_records += 1
                new_training_eligible += 1 if record["training_eligible"] else 0
            else:
                record["first_seen_run_id"] = existing["first_seen_run_id"]
                record["record_sha256"] = _record_sha(record)
                if existing["record_sha256"] != record["record_sha256"]:
                    raise RuntimeError(f"JANUS_OUTCOME_IMMUTABLE_RECEIPT_DRIFT:{proposal_id}")

    ordered = list(records_by_id.values())[-max_records:]
    training_records = [r for r in ordered if r.get("training_eligible") is True]
    memory = {
        "schema": MEMORY_SCHEMA,
        "status": "VERIFIED_OUTCOME_MEMORY_READY",
        "policy": {
            "silence_is_negative_evidence": False,
            "rejected_provenance_is_negative_evidence": False,
            "only_target_local_verify_pass_is_positive_feedback": True,
            "native_model_selected_required_for_training_prior": True,
            "clean_patch_lineage_required_for_training_prior": True,
            "patch_diff_must_equal_proposal_files": True,
            "receipt_commit_must_descend_exactly_from_patch": True,
            "feedback_grants_mutation_authority": False,
            "historical_verify_pass_is_world_truth": False,
            "target_local_reverification_still_required": True,
            "max_records": max_records,
            "decision_prior_cap_nll": PRIOR_CAP_NLL,
        },
        "record_count": len(ordered),
        "training_eligible_count": len(training_records),
        "records": ordered,
    }
    summary = {
        "schema": "janus.verified_outcome_scan.v1",
        "status": "PASS",
        "run_id": run_id,
        "verified_receipts_observed": observed,
        "unavailable_or_not_yet_verified": unavailable,
        "unavailable_details": unavailable_details[:MAX_RECORDS],
        "unavailable_reasons": {reason: sum(x["reason"] == reason for x in unavailable_details) for reason in ("BRANCH_NOT_PRESENT_IN_REMOTE_REFS", "BRANCH_CLONE_FAILED_DESPITE_REMOTE_REF", "BRANCH_REMOTE_ACCESS_UNVERIFIED", "TARGET_LOCAL_RECEIPT_MISSING")},
        "unavailable_details_are_training_evidence": False,
        "rejected_provenance_count": len(rejected_provenance),
        "rejected_provenance": rejected_provenance[:64],
        "rejected_provenance_is_negative_evidence": False,
        "new_records": new_records,
        "new_training_eligible": new_training_eligible,
        "total_records": len(ordered),
        "training_eligible_count": len(training_records),
        "silence_is_negative_evidence": False,
    }
    return memory, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-memory-root", required=True)
    ap.add_argument("--previous")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scan-summary", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--max-records", type=int, default=MAX_RECORDS)
    args = ap.parse_args()
    previous = Path(args.previous) if args.previous else None
    memory, summary = collect(Path(args.self_memory_root), previous, args.run_id, args.max_records)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(memory, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    scan = Path(args.scan_summary)
    scan.parent.mkdir(parents=True, exist_ok=True)
    scan.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
