"""BELL-style single-use claim for an independently admitted cross-repo queue entry.

No automatic execution: caller must provide an already verified queue entry and
explicit authorization. An ambiguous claim or dispatch is never retried.
"""
import hashlib
import base64
import os
import json
import re
import subprocess

from tools.conductor_organism_observation import gh_read
from tools.conductor_cross_repo_queue import ACTIVE

ROOT = "Hawkar-usls/Janus-Demiurge"


def execute_one(entry, *, authorized=False, read=gh_read, command=None):
    result = {"schema": "janus.conductor.bell_cross_repo.v1",
              "status": "HOLD_NOT_AUTHORIZED", "run_id": None,
              "authority_delta": 0, "entry": entry}
    # No implicit permission: production scope and stop state are mandatory.
    if os.environ.get("JANUS_STOP", "").lower() not in ("", "0", "false"):
        result["status"] = "HOLD_JANUS_STOP"
        return result
    if authorized and (os.environ.get("GITHUB_REPOSITORY") != ROOT or
                       os.environ.get("GITHUB_REF") != "refs/heads/main" or
                       os.environ.get("GITHUB_RUN_ATTEMPT") != "1"):
        result["status"] = "HOLD_EXECUTION_SCOPE"
        return result
    if not authorized:
        return result
    if not isinstance(entry, dict) or entry.get("reason") != "BELL_CLAIM_AND_CUSTODY_REQUIRED":
        result["status"] = "HOLD_NOT_ELIGIBLE"
        return result
    repo, workflow, sha = (entry.get(k) for k in ("repo", "workflow", "head_sha"))
    if not (isinstance(repo, str) and repo.startswith("Hawkar-usls/") and
            isinstance(workflow, str) and re.fullmatch(r"[\w.-]+\.ya?ml", workflow) and
            isinstance(sha, str) and re.fullmatch(r"[a-f0-9]{40}", sha) and
            type(entry.get("workflow_id")) is int and entry.get("source_blob_sha")):
        result["status"] = "HOLD_INVALID_ENTRY"
        return result
    try:
        head = read(f"repos/{repo}/commits/main")
        if not isinstance(head, dict) or head.get("sha") != sha:
            result["status"] = "HOLD_STALE_HEAD"
            return result
        meta = read(f"repos/{repo}/actions/workflows/{workflow}")
        if not isinstance(meta, dict) or meta.get("state") != "active" or meta.get("id") != entry["workflow_id"] or meta.get("path") != ".github/workflows/" + workflow:
            result["status"] = "HOLD_WORKFLOW_CHANGED"
            return result
        source = read(f"repos/{repo}/contents/.github/workflows/{workflow}?ref={sha}")
        if not isinstance(source, dict) or source.get("encoding") != "base64":
            result["status"] = "HOLD_SOURCE_UNKNOWN"
            return result
        raw = base64.b64decode("".join(source["content"].split()), validate=True)
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\\0" + raw).hexdigest()
        if blob != source.get("sha") or blob != entry["source_blob_sha"] or not re.search(rb"(?m)^  workflow_dispatch:\\s*(?:#.*)?$", raw):
            result["status"] = "HOLD_SOURCE_ADMISSION_CHANGED"
            return result
        for status in ACTIVE:
            runs = read(f"repos/{repo}/actions/workflows/{entry['workflow_id']}/runs?status={status}&per_page=1")
            if not isinstance(runs, dict) or type(runs.get("total_count")) is not int:
                result["status"] = "HOLD_ACTIVE_UNKNOWN"
                return result
            if runs["total_count"]:
                result["status"] = "HOLD_ACTIVE_RUN"
                return result
    except (KeyError, TypeError, ValueError):
        result["status"] = "HOLD_PREFLIGHT_UNKNOWN"
        return result
    # Claim lives in canonical CONDUCTOR repository, never in the child organ.
    identity = json.dumps([repo, workflow, sha, entry["source_blob_sha"]], separators=(",", ":"))
    claim_id = hashlib.sha256(identity.encode()).hexdigest()
    claim = "refs/heads/janus/bell-cross-repo/" + claim_id
    result["claim_ref"] = claim
    runner = command or (lambda argv: subprocess.run(argv, capture_output=True, text=True, timeout=30))
    try:
        root_head = read(f"repos/{ROOT}/commits/main")
        if not isinstance(root_head, dict) or not re.fullmatch(r"[a-f0-9]{40}", str(root_head.get("sha", ""))):
            result["status"] = "HOLD_ROOT_HEAD_UNKNOWN"
            return result
        created = runner(["gh", "api", "--method", "POST", f"repos/{ROOT}/git/refs",
                          "-f", "ref=" + claim, "-f", "sha=" + root_head["sha"]])
        if created.returncode:
            result["status"] = "HOLD_CLAIM_EXISTS_OR_UNKNOWN"
            return result
        # Claim is consumed even if the next check fails: never auto-retry.
        head2 = read(f"repos/{repo}/commits/main")
        if not isinstance(head2, dict) or head2.get("sha") != sha:
            result["status"] = "HOLD_CHANGED_AFTER_CLAIM"
            return result
        # Recheck every active state AFTER the atomic claim, including a new concurrent run.
        for status in ACTIVE:
            runs = read(f"repos/{repo}/actions/workflows/{entry['workflow_id']}/runs?status={status}&per_page=1")
            if not isinstance(runs, dict) or type(runs.get("total_count")) is not int:
                result["status"] = "HOLD_POSTCLAIM_ACTIVE_UNKNOWN"
                return result
            if runs["total_count"]:
                result["status"] = "HOLD_POSTCLAIM_ACTIVE_RUN"
                return result
        if os.environ.get("JANUS_STOP", "").lower() not in ("", "0", "false"):
            result["status"] = "HOLD_POSTCLAIM_STOP"
            return result
        child = runner(["gh", "workflow", "run", workflow, "-R", repo, "--ref", "main"])
        result["status"] = "HOLD_DISPATCH_UNCERTAIN_NO_RETRY"
        # GitHub CLI may return success without a run URL. Never fabricate a run ID.
        if child.returncode == 0:
            result["status"] = "DISPATCH_ACCEPTED_RUN_ID_PENDING_INDEPENDENT_READBACK"
    except (OSError, subprocess.SubprocessError, ValueError):
        result["status"] = "HOLD_TRANSPORT_UNKNOWN_NO_RETRY"
    return result
