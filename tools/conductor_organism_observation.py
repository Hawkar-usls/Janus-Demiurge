"""Read-only federation observation for the existing Demiurge Conductor.

No dispatch, credentials escalation, provider calls or legacy callback execution.
Run receipts are workflow observations, not proof of organ liveness or delivery.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import quote

ROOT = "Hawkar-usls/Janus"
MANIFEST = "organism/JANUS_ORGANISM_v1.json"
OWNER = "Hawkar-usls/"
SHA = re.compile(r"^[0-9a-f]{40}$")
GIT_OID = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
REPO = re.compile(r"^Hawkar-usls/[A-Za-z0-9_.-]+$")
CONTROLS = {
    "activator": ("Hawkar-usls/Hawkar-usls", "janus-activator-real-launch-v2.yml"),
    "key": ("Hawkar-usls/Janus-Demiurge", "key-r21-periodic-observer.yml"),
    "nexus": ("Hawkar-usls/Janus-Demiurge", "janus-rex-nexus.yml"),
    "spawnch": ("Hawkar-usls/Demi_Head", "spawnch-pulse-r11.yml"),
    "home": ("Hawkar-usls/Janus_Genesis", "janus-habitat-cloud-home-v1.yml"),
    "conductor": ("Hawkar-usls/Janus-Demiurge", "janus-demiurge-conductor.yml"),
}
# Explicit proposed control ordering; NOT derived from cyclic data-flow edges.
DEPENDENCIES = {
    "activator": [],
    "key": ["activator"],
    "nexus": ["activator"],
    "home": ["activator"],
    "spawnch": ["key", "nexus", "home"],
    "conductor": ["key", "nexus", "home"],
}


def gh_read(endpoint):
    """GET only, bounded and fail closed. Never retain raw API errors."""
    try:
        p = subprocess.run(["gh", "api", "--method", "GET", endpoint],
                           text=True, capture_output=True, timeout=20)
        if p.returncode:
            return None
        return json.loads(p.stdout)
    except (ValueError, OSError, subprocess.TimeoutExpired):
        return None


def read_manifest(read=gh_read):
    head = read(f"repos/{ROOT}/commits/main")
    sha = head.get("sha") if isinstance(head, dict) else None
    if not isinstance(sha, str) or not SHA.fullmatch(sha):
        raise ValueError("CANONICAL_HEAD_UNKNOWN")
    obj = read(f"repos/{ROOT}/contents/{MANIFEST}?ref={sha}")
    if not isinstance(obj, dict) or obj.get("encoding") != "base64":
        raise ValueError("CANONICAL_MANIFEST_UNKNOWN")
    raw = base64.b64decode("".join(obj["content"].split()), validate=True)
    manifest = json.loads(raw)
    if manifest.get("schema") != "janus.organism.v1" or manifest.get("canonical_repository") != ROOT:
        raise ValueError("CANONICAL_MANIFEST_INVALID")
    members = manifest.get("members")
    if not isinstance(members, dict) or not 1 <= len(members) <= 100:
        raise ValueError("CANONICAL_MEMBERS_INVALID")
    return manifest, sha, hashlib.sha256(raw).hexdigest()


def observe_member_link(repo, organ_key, read):
    """Verify a public member's declaration at its pinned default-branch commit.

    An inaccessible or absent file remains UNKNOWN: the API reader does not
    distinguish a 404 from an authorization or transport failure.
    """
    unknown = {"state": "UNKNOWN", "runtime_connection": "UNKNOWN"}
    if not isinstance(repo, str) or not REPO.fullmatch(repo):
        return unknown
    metadata = read(f"repos/{repo}")
    if not isinstance(metadata, dict) or metadata.get("private") is not False:
        return unknown
    branch = metadata.get("default_branch")
    if not isinstance(branch, str) or not branch:
        return unknown
    head = read(f"repos/{repo}/commits/{quote(branch, safe='')}")
    commit = head.get("sha") if isinstance(head, dict) else None
    if not isinstance(commit, str) or not GIT_OID.fullmatch(commit):
        return unknown
    result = {**unknown, "commit": commit}
    obj = read(f"repos/{repo}/contents/.janus/JANUS_ORGANISM_LINK.json?ref={commit}")
    if not isinstance(obj, dict) or obj.get("encoding") != "base64":
        return result
    encoded = obj.get("content")
    blob = obj.get("sha")
    if (not isinstance(encoded, str) or len(encoded) > 90000
            or not isinstance(blob, str) or not GIT_OID.fullmatch(blob)
            or len(blob) != len(commit)):
        return {**result, "state": "INVALID_LINK"}
    try:
        raw = base64.b64decode("".join(encoded.split()), validate=True)
        if len(raw) > 65536:
            raise ValueError("LINK_TOO_LARGE")
        header = b"blob " + str(len(raw)).encode() + b"\0"
        hasher = hashlib.sha1 if len(blob) == 40 else hashlib.sha256
        actual = hasher(header + raw).hexdigest()
        if actual != blob:
            raise ValueError("LINK_BLOB_MISMATCH")
        link = json.loads(raw)
    except (ValueError, TypeError, UnicodeDecodeError):
        return {**result, "state": "INVALID_LINK"}
    if not isinstance(link, dict):
        return {**result, "state": "INVALID_LINK", "blob_sha": blob}
    matches = (
        link.get("schema") == "janus.organism.member_link.v1"
        and link.get("organism_id") == "JANUS_FEDERATED_ORGANISM"
        and link.get("canonical_manifest") == f"{ROOT}:{MANIFEST}"
        and isinstance(link.get("member_repository"), str)
        and link["member_repository"].lower() == repo.lower()
        and link.get("organ_key") == organ_key
    )
    return {**result, "state": "DECLARATION_MATCH" if matches else "DECLARATION_MISMATCH",
            "blob_sha": blob}


def observe_runs(repo, read, workflow=None):
    if not isinstance(repo, str) or not REPO.fullmatch(repo):
        return {"state": "UNKNOWN_REPO"}
    prefix = f"repos/{repo}/actions/"
    if workflow:
        meta = read(prefix + "workflows/" + quote(workflow, safe=""))
        if not isinstance(meta, dict) or meta.get("path") != ".github/workflows/" + workflow:
            return {"state": "WORKFLOW_UNKNOWN"}
        if meta.get("state") != "active":
            return {"state": "WORKFLOW_NOT_ACTIVE", "workflow_state": meta.get("state")}
        wid = meta.get("id")
        if type(wid) is not int:
            return {"state": "WORKFLOW_ID_UNKNOWN"}
        prefix += f"workflows/{wid}/"
    data = read(prefix + "runs?per_page=10")
    if not isinstance(data, dict) or not isinstance(data.get("workflow_runs"), list):
        return {"state": "OBSERVATION_UNKNOWN"}
    observations = []
    for row in data["workflow_runs"]:
        if not isinstance(row, dict) or type(row.get("id")) is not int:
            continue
        if workflow and row.get("path") != ".github/workflows/" + workflow:
            continue
        observations.append({k: row.get(k) for k in (
            "id", "name", "path", "status", "conclusion", "event",
            "head_sha", "head_branch", "created_at", "run_started_at", "updated_at", "run_attempt")})
    return {"state": "RUN_HISTORY_OBSERVED" if observations else "NO_RUN_IN_WINDOW",
            "window": 10, "total_count": data.get("total_count"),
            "runs": observations}


def lifecycle_observation(observation):
    """Observed workflow state is a separate axis from organ lifecycle."""
    if observation.get("state") != "RUN_HISTORY_OBSERVED":
        return {"workflow_state": "UNKNOWN", "organ_state": "HOLD",
                "run_ids": [], "admission": "UNKNOWN", "connection": "UNKNOWN",
                "learning": "UNKNOWN", "persistence": "UNKNOWN"}
    rows = observation.get("runs", [])
    states = {"queued": "STARTING", "requested": "STARTING", "waiting": "STARTING",
              "pending": "STARTING", "in_progress": "RUNNING"}
    observed = []
    for row in rows:
        status, conclusion = row.get("status"), row.get("conclusion")
        if status == "completed":
            state = ("COMPLETED_SUCCESS" if conclusion == "success" else
                     "COMPLETED_NON_SUCCESS" if conclusion else "UNKNOWN")
        else:
            state = states.get(status, "UNKNOWN")
        observed.append({"run_id": row.get("id"), "workflow_state": state,
                         "head_sha": row.get("head_sha"), "event": row.get("event"),
                         "updated_at": row.get("updated_at")})
    return {"workflow_state": "HISTORY_OBSERVED", "organ_state": "HOLD",
            "run_ids": [r["run_id"] for r in observed], "workflow_observations": observed,
            "admission": "UNKNOWN", "connection": "UNKNOWN",
            "learning": "UNKNOWN", "persistence": "UNKNOWN"}


def discover_enrollment(manifest, read):
    """Discover newly visible public repositories; never grant install authority."""
    canonical = {v["repo"].lower(): k for k, v in manifest["members"].items()
                 if isinstance(v, dict) and isinstance(v.get("repo"), str)
                 and v.get("class") != "PRIVATE_GATED"}
    seen = {}
    complete = False
    for page in range(1, 4):
        rows = read(f"users/Hawkar-usls/repos?type=owner&per_page=100&page={page}")
        if not isinstance(rows, list):
            break
        for row in rows:
            if not isinstance(row, dict) or row.get("private") is not False:
                continue
            repo = row.get("full_name")
            if isinstance(repo, str) and REPO.fullmatch(repo):
                seen[repo.lower()] = row
        if len(rows) < 100:
            complete = True
            break
    proposals = []
    for lower, row in sorted(seen.items()):
        repo = row["full_name"]
        key = canonical.get(lower)
        if row.get("archived") is not False or row.get("fork") is not False:
            state = "HOLD_ARCHIVE_OR_FORK"
        elif key is None:
            state = "HOLD_NOT_IN_BASE_MANIFEST"
        else:
            # Query contents, not a failed individual file lookup: only a
            # successful directory enumeration can establish absence.
            paths = read(f"repos/{repo}/contents/.github/workflows")
            if not isinstance(paths, list) or len(paths) >= 1000:
                state = "UNKNOWN_WORKFLOW_INVENTORY"
            elif any(isinstance(p, dict) and p.get("name") == "conductor-repository-node.yml" for p in paths):
                state = "NODE_FILE_PRESENT_UNVERIFIED"
            elif lower == "hawkar-usls/janus-demiurge":
                state = "ROOT_CONDUCTOR_PRESENT"
            else:
                state = "PROPOSE_NODE_PR"
        proposals.append({"repository": repo, "organ_key": key, "state": state,
                          "install_authorized": False, "authority_delta": 0})
    return {"inventory_complete": complete, "public_repositories_observed": len(seen),
            "entries": proposals, "automatic_install": False, "authority_delta": 0}


def environmental_immunity_observation(organs, observed_at, freshness_seconds=86400):
    """OEI R1: descriptive observation coverage only, never organ health or contagion."""
    if observed_at.tzinfo is None or type(freshness_seconds) is not int or freshness_seconds <= 0:
        raise ValueError("OEI_WINDOW_INVALID")
    def parse_time(value):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else None
        except (AttributeError, TypeError, ValueError):
            return None

    members = {}
    for key, organ in sorted(organs.items()):
        obs = organ["observation"]
        valid = []
        for run in obs.get("runs", []):
            if type(run.get("id")) is not int or run["id"] <= 0:
                continue
            updated = parse_time(run.get("updated_at"))
            if updated is not None and updated <= observed_at:
                valid.append((updated, run["id"]))
        latest = max(valid) if valid else None
        age = (observed_at - latest[0]).total_seconds() if latest else None
        state = ("FRESH_RUN_METADATA" if age <= freshness_seconds else "STALE_RUN_METADATA") if age is not None else "UNKNOWN"
        members[key] = {"repository": organ["repository"], "metadata_state": state,
                        "latest_observed_run_id": latest[1] if latest else None,
                        "latest_update_at": latest[0].isoformat() if latest else None,
                        "age_seconds": age, "source_state": obs.get("state"),
                        "organ_health": "UNKNOWN", "edge_exposure": "UNKNOWN",
                        "contamination": "UNKNOWN"}
    counts = {state: sum(row["metadata_state"] == state for row in members.values())
              for state in ("FRESH_RUN_METADATA", "STALE_RUN_METADATA", "UNKNOWN")}
    total = len(members)
    fresh = counts["FRESH_RUN_METADATA"]
    return {"schema": "janus.oei.environment_observation.r1.v1",
            "scope": "CANONICAL_MEMBER_RUN_METADATA_ONLY",
            "contract_commit": "34fb9a0ae367884af054887695a9aabb75c51bec",
            "observed_at": observed_at.isoformat(), "freshness_seconds": freshness_seconds,
            "members": members, "counts": counts, "member_count": total,
            "fresh_metadata_coverage": fresh / total if total else None,
            "risk_bounds": [0, 1] if total else None,
            "risk_status": "UNKNOWN_NO_VERIFIED_EDGE_EXPOSURE_OR_OUTCOME",
            "independent_replication": "NOT_EVALUATED",
            "causal_claim": "NOT_ESTABLISHED", "repair_authorized": False,
            "training_admission": False, "authority_delta": 0, "gs_delta": 0}


def collect(read=gh_read):
    manifest, sha, digest = read_manifest(read)
    # COOLING TOWER / WAVE RIDER: seal independent GET probes, drain
    # all admitted work, and retain stable ordering. No dispatch authority.
    members = sorted(manifest["members"].items())
    if any(not isinstance(row, dict) for _, row in members):
        raise ValueError("CANONICAL_MEMBER_INVALID")

    def member_probe(item):
        key, row = item
        repo, kind = row.get("repo"), row.get("class")
        observation = ({"state": "PRIVATE_OR_UNBOUND_HOLD"}
                       if kind == "PRIVATE_GATED" or not repo
                       else observe_runs(repo, read))
        link = ({"state": "PRIVATE_OR_UNBOUND_HOLD", "runtime_connection": "UNKNOWN"}
                if kind == "PRIVATE_GATED" or not repo
                else observe_member_link(repo, key, read))
        return key, {"repository": repo if kind != "PRIVATE_GATED" else None,
                     "class": kind, "observation": observation,
                     "member_link": link,
                     "organ_liveness": "UNKNOWN", "delivery": "UNKNOWN",
                     "lifecycle": lifecycle_observation(observation)}

    def control_probe(item):
        key, (repo, workflow) = item
        observation = observe_runs(repo, read, workflow)
        return key, {"repository": repo, "workflow": workflow,
                     "observation": observation,
                     "lifecycle": lifecycle_observation(observation),
                     "proposed_dependencies": DEPENDENCIES[key],
                     "admission": "HOLD_PENDING_CAUSAL_RECEIPTS"}

    control_items = list(CONTROLS.items())
    if read is gh_read:
        # Original Cooling Tower six-slot ceiling; one blocking GET per worker.
        with ThreadPoolExecutor(max_workers=6, thread_name_prefix="janus-observe") as pool:
            member_futures = [pool.submit(member_probe, item) for item in members]
            control_futures = [pool.submit(control_probe, item) for item in control_items]
            organs = dict(f.result() for f in member_futures)
            controls = dict(f.result() for f in control_futures)
    else:
        # Preserve the existing injected-reader contract.
        organs = dict(map(member_probe, members))
        controls = dict(map(control_probe, control_items))
    # Workflow success, even at a real SHA, cannot satisfy dependency receipts.
    # The native choice / dispatch path is not expanded by this shadow audit.
    from tools.conductor_resource_routing_r36b4 import observe as resource_observe
    enrollment = discover_enrollment(manifest, read)
    resource_feedback = resource_observe(manifest, enrollment, read)
    observed_at = datetime.now(timezone.utc)
    return {
        "schema": "janus.demiurge.conductor_organism_observation.v2",
        "observed_at": observed_at.isoformat(),
        "environmental_immunity_r1": environmental_immunity_observation(organs, observed_at),
        "manifest_repository": ROOT, "manifest_sha": sha,
        "manifest_sha256": digest, "manifest_version": manifest.get("version"),
        "member_count": len(organs), "organs": organs, "controls": controls,
        "enrollment": enrollment,
        "resource_routing_r36b4": resource_feedback,
        "observed_member_count": sum(
            x["observation"]["state"] == "RUN_HISTORY_OBSERVED" for x in organs.values()),
        "resource_policy": {"provider": "github_actions", "paid_allowed": False,
                            "external_provider_allowed": False,
                            "free_quota_verified": False},
        "organism_status": "HOLD", "dispatch_count": 0,
        "dependency_contract": "PROPOSED_ORDER_NOT_ADMISSION",
        "authority_delta": 0, "production_promotion": False,
    }
