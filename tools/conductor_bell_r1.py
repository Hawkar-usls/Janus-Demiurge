"""BELL R1 Chinese Wall: bounded recovery planning for canonical JANUS members.

Read-only live exam. No dispatch, token escalation, budget reservation, runner
keepalive or authority promotion. A successful workflow is not organ liveness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from tools.conductor_organism_observation import read_manifest, observe_runs, gh_read, REPO

NODE = "conductor-repository-node.yml"
ROOT_NODE = "janus-demiurge-conductor.yml"
ROOT_REPO = "hawkar-usls/janus-demiurge"
SPECIALIZED_NODES = {"hawkar-usls/janus-agape": "agape-conductor.yml"}
ACTIVE = {"queued", "requested", "waiting", "pending", "in_progress"}
RETRYABLE = {"failure", "timed_out"}


def ring(members):
    """Each admitted public binding has two distinct successors when possible."""
    bound = {k: v["repo"] for k, v in members.items()
             if isinstance(v, dict) and v.get("class") != "PRIVATE_GATED"
             and isinstance(v.get("repo"), str) and REPO.fullmatch(v["repo"])}
    if len({r.lower() for r in bound.values()}) != len(bound):
        raise ValueError("BELL_DUPLICATE_REPOSITORY")
    order = sorted(bound)
    nodes = {}
    for i, key in enumerate(order):
        width = min(2, len(order) - 1)
        nodes[key] = {
            "repository": bound[key],
            "workflow": ROOT_NODE if bound[key].lower() == ROOT_REPO else SPECIALIZED_NODES.get(bound[key].lower(), NODE),
            "watch": [order[(i+j) % len(order)] for j in range(1, width+1)],
            "watched_by": [order[(i-j) % len(order)] for j in range(1, width+1)],
        }
    for key, row in nodes.items():
        assert key not in row["watch"] and len(set(row["watch"])) == len(row["watch"])
        for target in row["watch"]:
            assert key in nodes[target]["watched_by"]
    return nodes


def classify(observation):
    state = observation.get("state")
    if state != "RUN_HISTORY_OBSERVED":
        return {"state": "HOLD_" + str(state), "run_id": None}
    observed = observation.get("runs")
    if not isinstance(observed, list):
        return {"state": "HOLD_INVALID_RUN_HISTORY", "run_id": None}
    def valid_row(row):
        if (not isinstance(row, dict) or type(row.get("id")) is not int
                or row["id"] <= 0 or not isinstance(row.get("head_branch"), str)
                or not row["head_branch"] or not isinstance(row.get("created_at"), str)):
            return False
        try:
            return datetime.fromisoformat(row["created_at"].replace("Z", "+00:00")).tzinfo is not None
        except (ValueError, OverflowError):
            return False
    if (not all(valid_row(row) for row in observed)
            or len({row["id"] for row in observed}) != len(observed)):
        return {"state": "HOLD_INVALID_RUN_HISTORY", "run_id": None}
    rows = [r for r in observed if r["head_branch"] == "main"]
    if not rows:
        return {"state": "HOLD_NO_MAIN_RUN", "run_id": None}
    # Never propose recovery if any observed main run is active or ambiguous.
    if any(r.get("status") in ACTIVE for r in rows):
        return {"state": "ACTIVE_OBSERVED_NO_WAKE", "run_id": None}
    if any(r.get("status") != "completed" for r in rows):
        return {"state": "HOLD_NONTERMINAL_UNKNOWN", "run_id": None}
    latest = max(rows, key=lambda r: (r["created_at"], r["id"]))
    c = latest.get("conclusion")
    status = ("REVIEW_RETRYABLE_FAILURE" if c in RETRYABLE else
              "IDLE_OR_COMPLETED_NO_WAKE" if c == "success" else
              "HOLD_STOP_OR_UNKNOWN")
    # A terminal row in a bounded history page cannot establish absence of
    # active work outside that page. Keep the real row, but report uncertainty.
    total = observation.get("total_count")
    complete = type(total) is int and total >= 0 and total == len(observed)
    if not complete:
        status = "HOLD_INCOMPLETE_RUN_HISTORY"
    return {"state": status, "run_id": latest["id"],
            "conclusion": c, "source_sha": latest.get("head_sha"),
            "updated_at": latest.get("updated_at"),
            "history_complete": complete, "history_total_count": total,
            "history_rows_observed": len(observed)}


def request_id(manifest_sha, target, task_id, generation, failed_run):
    payload = [manifest_sha, target, task_id, generation, failed_run]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def recovery_candidate(manifest_sha, target, node, observation, task_id, generation):
    """Construct a proposal, never an authorization or a network operation."""
    if observation.get("state") != "REVIEW_RETRYABLE_FAILURE":
        return None
    if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 128:
        return None
    if type(generation) is not int or generation < 0:
        return None
    rid = observation.get("run_id")
    if type(rid) is not int or rid <= 0 or not node.get("watched_by"):
        return None
    return {
        "bell_id": request_id(manifest_sha, target, task_id, generation, rid),
        "target": target, "task_id": task_id, "generation": generation,
        "failed_run_id": rid, "primary_witness": node["watched_by"][0],
        "backup_witnesses": node["watched_by"][1:],
        "status": "PROPOSAL_ONLY",
        "required_gates": [
            "GLOBAL_STOP_CLEAR", "TARGET_ENABLED_AND_PINNED",
            "FRESH_EXACT_TASK_FAILURE_AND_UNFINISHED_TASK",
            "VERIFIED_CHECKPOINT_AND_GENERATION", "BEACON_CAUSAL_RECEIPT",
            "KEY_ROWAN_ATOMIC_ZERO_PAID_RESERVATION",
            "ANARCHY_RETRY_BUDGET_AND_COOLDOWN",
            "ATOMIC_TARGET_LEASE_AND_BELL_ID_DEDUP",
            "NO_ACTIVE_OR_QUEUED_RUN", "AUTHORIZED_SCOPED_DISPATCH",
        ],
        "authority_delta": 0,
    }


def audit(read=gh_read):
    manifest, sha, digest = read_manifest(read)
    nodes = ring(manifest["members"])
    for key, row in nodes.items():
        obs = observe_runs(row["repository"], read, row["workflow"])
        row["observation"] = classify(obs)
        # No durable task queue/checkpoint/admission is bound in this revision.
        row["task_binding"] = "HOLD_UNVERIFIED"
        row["dispatch_authorized"] = False
        row["organ_liveness"] = "UNKNOWN"
    states = {}
    for row in nodes.values():
        state = row["observation"]["state"]
        states[state] = states.get(state, 0) + 1
    return {
        "schema": "janus.conductor.bell.r1.observation",
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha": sha, "manifest_sha256": digest,
        "canonical_count": len(manifest["members"]),
        "bound_count": len(nodes),
        "unbound": sorted(set(manifest["members"]) - set(nodes)),
        "topology": nodes, "observation_counts": states,
        "automatic_recovery": False, "dispatch_count": 0,
        "paid_allowed": False, "authority_delta": 0,
        "status": "HOLD_PENDING_LIVE_CAUSAL_RECOVERY",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = audit()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in (
        "status", "canonical_count", "bound_count", "unbound",
        "observation_counts", "dispatch_count", "authority_delta")}, sort_keys=True))


if __name__ == "__main__":
    main()
