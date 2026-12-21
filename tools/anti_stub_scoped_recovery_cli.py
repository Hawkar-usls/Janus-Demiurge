"""Read-only Git adapter for the original scoped restoration assessor.

No external code execution, target source writes, dispatch, or promotion.
Only new output files inside runtime/anti-stub-scoped-recovery are permitted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from restored.anti_stub_scoped_recovery import (
    REPO, TARGET, JOURNAL, INSTALL, ARCHIVE, ARCHIVE_FILE_BLOB, GOOD_BLOB,
    FUNCTION_SHA, SCHEMA, Hold, digest, git_blob, assess,
)

def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args], timeout=15)


def exact_archive(root: Path, *, git_read=git) -> tuple[bytes, bytes, dict]:
    """Verify independent archive and installed historical source before use."""
    good = git_read(root, "show", INSTALL + ":" + TARGET)
    if git_blob(good) != GOOD_BLOB or len(good) > 24_000:
        raise Hold("TRUSTED_INSTALL_SOURCE_MISMATCH")
    actual = (root / JOURNAL).read_bytes()
    if (not actual or len(actual) > 25_000 or
            git_blob(actual) != ARCHIVE_FILE_BLOB):
        raise Hold("CANONICAL_ARCHIVE_ABSENT_OR_TAMPERED")
    try:
        pin = git_read(root, "show", ARCHIVE + ":" + JOURNAL)
    except subprocess.CalledProcessError:
        # Squash merges can leave the original PR head outside fetch refs.
        # Never trust a fallback by path or mutable branch: the fixed Git
        # blob hash must match the original independently archived bytes.
        pin = actual
    if (not pin or len(pin) > 25_000 or
            git_blob(pin) != ARCHIVE_FILE_BLOB or actual != pin):
        raise Hold("CANONICAL_ARCHIVE_ABSENT_OR_TAMPERED")
    evidence = json.loads(pin)
    if (
        evidence.get("schema") != "janus.self_writer.real_operational_repair.v1"
        or evidence.get("record_id") != "JANUS_SELF_WRITER_REAL_REPAIR_001"
        or evidence.get("repository") != REPO
        or evidence.get("installation", {}).get("merge_commit_sha") != INSTALL
        or evidence.get("installation", {}).get("postmerge_target_git_blob_sha") != GOOD_BLOB
        or evidence.get("installation", {}).get("model_can_modify_main_directly") is not False
        or evidence.get("typed_compilation", {}).get("source_sha256") != FUNCTION_SHA
        or evidence.get("model_proposal", {}).get("raw_source_admitted") is not False
        or evidence.get("rollback", {}).get("isolated_rehearsal") !=
           "PASS_IN_READONLY_INDEPENDENT_GIT_WORKER"
        or evidence.get("rollback", {}).get("production_rollback_executed") is not False
        or evidence.get("limits", {}).get("full_autonomy_status") != "PARTIAL"
    ):
        raise Hold("SOURCE_CERTIFICATE_INVALID")
    if subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor",
                       INSTALL, "HEAD"], check=False, timeout=15).returncode != 0:
        raise Hold("INSTALL_NOT_IN_ACTIVE_HISTORY")
    source = evidence["typed_compilation"]["source"]
    if (not isinstance(source, str) or digest(source.encode()) != FUNCTION_SHA
        or good.count(source.encode()) != 1):
        raise Hold("KNOWN_GOOD_MODEL_INTENT_NOT_EXACT")
    return good, pin, evidence


def evaluate(root: Path) -> tuple[dict, bytes | None]:
    if (root / ".git").is_dir() is False:
        raise Hold("EXPECTED_REAL_GIT_CHECKOUT")
    head = git(root, "rev-parse", "HEAD").decode().strip()
    trusted, raw_cert, _ = exact_archive(root)
    source = (root / TARGET).read_bytes()
    decision = assess(source, trusted, head, digest(raw_cert))
    return decision, trusted if decision["status"] == "SCOPED_RESTORE_PR_ELIGIBLE" else None


def scoped_output(path: Path, workspace: Path) -> Path:
    root = workspace.resolve() / "runtime" / "anti-stub-scoped-recovery"
    if root.resolve() != root:
        raise Hold("OUTPUT_ROOT_SYMLINK")
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved == root or path.is_symlink():
        raise Hold("OUTPUT_OUTSIDE_SCOPED_RUNTIME")
    if resolved.exists():
        raise Hold("OUTPUT_IMMUTABLE")
    return resolved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--candidate", type=Path)
    args = ap.parse_args()
    try:
        out = scoped_output(args.out, Path.cwd())
        candidate = scoped_output(args.candidate, Path.cwd()) if args.candidate else None
        if candidate == out:
            raise Hold("OUTPUT_PATH_COLLISION")
    except (Hold, OSError, ValueError) as exc:
        print("JANUS_SCOPED_RECOVERY=HOLD_FAIL_CLOSED:" + str(exc))
        return 1
    try:
        result, trusted = evaluate(args.root.resolve())
        if candidate is not None and trusted is not None:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            with candidate.open("xb") as stream:
                stream.write(trusted)
    except (Hold, OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired) as exc:
        result = {"schema": SCHEMA, "status": "HOLD_FAIL_CLOSED",
                  "reason": str(exc)[:140], "auto_merge": False,
                  "production_modified": False, "authority_delta": 0,
                  "full_autonomy": False}
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    except OSError:
        print("JANUS_SCOPED_RECOVERY=HOLD_FAIL_CLOSED:OUTPUT_UNAVAILABLE")
        return 1
    print("JANUS_SCOPED_RECOVERY=" + result["status"])
    return 1 if result["status"] == "HOLD_FAIL_CLOSED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
