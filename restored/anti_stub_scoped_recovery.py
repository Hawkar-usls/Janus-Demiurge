"""Pure evidence-bound restoration assessment; no process or filesystem writes.

The original Git subprocess adapter lives in tools.anti_stub_scoped_recovery_cli.
This module preserves the historical assessor, constants, and decision contract.
"""
from __future__ import annotations

import hashlib
import re

REPO = "Hawkar-usls/janus-meta-registry"
TARGET = "modules/autonomy_coder/real_operational_consumer.py"
JOURNAL = "data/self_writer/JANUS_SELF_WRITER_REAL_REPAIR_001.json"
INSTALL = "1245c05f0002cce3193e50d8a5edb7f37a6c2d87"
ARCHIVE = "a80e8301dc5897b0b2779db94a74bf55a2020852"
# The old PR head is not necessarily fetched in a clean post-squash clone.
# Pin the archived FILE bytes independently of branch object availability.
ARCHIVE_FILE_BLOB = "62d67d0bd1a83475c08ecb0bd40589034ce45071"
GOOD_BLOB = "c787f96523442cf314f2327bf57af658a06e1a47"
FUNCTION_SHA = "812096e5305073344e3a4e19a46e3f888f42f2d1760ef81ae8ba5fb76c625405"
SCHEMA = "janus.self_writer.scoped_recovery_plan.v1"
HEX40 = re.compile(r"[a-f0-9]{40}\Z")


class Hold(ValueError):
    pass


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def git_blob(raw: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def assess(current: bytes, good: bytes, head: str, proof_sha: str) -> dict:
    if not isinstance(head, str) or not HEX40.fullmatch(head):
        raise Hold("INVALID_PARENT_SHA")
    if not isinstance(proof_sha, str) or len(proof_sha) != 64:
        raise Hold("INVALID_CERTIFICATE_SHA")
    if git_blob(good) != GOOD_BLOB:
        raise Hold("RESTORE_TARGET_NOT_SIGNED_SOURCE")
    if len(current) > 24_000 or not current:
        raise Hold("LIVE_SOURCE_UNSAFE")
    base = {
        "schema": SCHEMA,
        "target_repository": REPO,
        "only_allowed_path": TARGET,
        "main_head_sha": head,
        "current_source_blob": git_blob(current),
        "trusted_installed_source_blob": GOOD_BLOB,
        "historical_install_commit": INSTALL,
        "independent_archive_commit": ARCHIVE,
        "archive_content_sha256": proof_sha,
        "new_code_written_by_model": False,
        "repair_kind": "RESTORE_EXACT_PREVIOUSLY_VERIFIED_CODE_ONLY",
        "human_review_required": True,
        "independent_ci_required": True,
        "auto_merge": False,
        "production_modified": False,
        "production_rollback_executed": False,
        "new_provider_jobs": False,
        "new_rowan_credits": False,
        "authority_delta": 0,
        "full_autonomy": False,
    }
    if current == good:
        return {**base, "status": "IDLE_KNOWN_GOOD"}
    return {**base, "status": "SCOPED_RESTORE_PR_ELIGIBLE",
            "candidate_branch": "janus/recover-repair001-" + git_blob(current)[:16],
            "patch_files": [TARGET],
            "changed_source_will_not_be_executed": True,
            "candidate_source_sha256": digest(good)}


if __name__ == "__main__":
    raise SystemExit("Use python -m tools.anti_stub_scoped_recovery_cli with scoped runtime outputs")
