#!/usr/bin/env python3
"""Bounded JANUS maintenance cycle: observe, verify recovery liveness, queue improvements.

This module is intentionally read-only. SENTINEL retains its existing CAS,
cooldown, allowlist and bounded-dispatch authority; this observer never dispatches
workflows, changes model weights, promotes candidates, or edits source files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

REPO = "Hawkar-usls/Janus-Demiurge"
API = "https://api.github.com/repos/" + REPO
SCHEMA = "janus.maintenance_cycle.receipt.v1"
WORKFLOWS = {
    "native_learning": "janus-native-model.yml",
    "conductor": "janus-demiurge-conductor.yml",
    "recovery_a": "sentinel-node-a.yml",
    "recovery_b": "sentinel-node-b.yml",
    "recovery_c": "sentinel-node-c.yml",
    "recovery_worker": "essence-v44-github-async.yml",
}
MAX_RESPONSE = 256_000
RUN_ID = re.compile(r"^[1-9][0-9]{0,19}$")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _request(path: str, token: str, opener=urllib.request.urlopen):
    if not path.startswith("/actions/workflows/") or not path.endswith("/runs?branch=main&per_page=5"):
        raise ValueError("MAINTENANCE_API_ROUTE_NOT_ALLOWED")
    req = urllib.request.Request(
        API + path,
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "JANUS-Maintenance-Cycle/1.0",
            "Authorization": "Bearer " + token,
        },
    )
    with opener(req, timeout=15) as response:
        if response.status != 200:
            raise ValueError("MAINTENANCE_API_NOT_200")
        raw = response.read(MAX_RESPONSE + 1)
    if len(raw) > MAX_RESPONSE:
        raise ValueError("MAINTENANCE_API_RESPONSE_TOO_LARGE")
    value = json.loads(raw)
    if not isinstance(value, dict) or not isinstance(value.get("workflow_runs"), list):
        raise ValueError("MAINTENANCE_RUN_INVENTORY_INVALID")
    return value["workflow_runs"]


def observe_workflow(key, filename, token, *, fetch=_request):
    try:
        rows = fetch("/actions/workflows/" + filename + "/runs?branch=main&per_page=5", token)
        if len(rows) > 5:
            raise ValueError("TOO_MANY_RUNS")
        valid = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("INVALID_RUN_ROW")
            if row.get("event") == "pull_request":
                continue
            run_id = str(row.get("id", ""))
            if not RUN_ID.fullmatch(run_id):
                raise ValueError("INVALID_RUN_ID")
            if row.get("head_branch") not in ("main", None):
                continue
            if row.get("status") not in ("queued", "in_progress", "completed", "waiting", "requested", "pending"):
                raise ValueError("INVALID_RUN_STATUS")
            if row.get("event") not in ("schedule", "push", "workflow_dispatch", "workflow_run"):
                continue
            valid.append({
                "run_id": run_id,
                "status": row["status"],
                "conclusion": row.get("conclusion"),
                "event": row["event"],
                "created_at": row.get("created_at"),
                "head_sha": row.get("head_sha"),
                "html_url": row.get("html_url"),
            })
        valid.sort(key=lambda x: (x["created_at"] or "", int(x["run_id"])), reverse=True)
        if not valid:
            return {"key": key, "workflow": filename, "status": "UNKNOWN_NO_MAIN_RUN",
                    "latest": None}
        latest = valid[0]
        if latest["status"] != "completed":
            status = "RUNNING_OR_QUEUED"
        elif latest["conclusion"] == "success":
            status = "LATEST_RUN_SUCCESS"
        elif latest["conclusion"] in ("failure", "timed_out", "action_required"):
            status = "LATEST_RUN_FAILED"
        elif latest["conclusion"] in ("cancelled", "skipped", "neutral"):
            status = "LATEST_RUN_NON_SUCCESS"
        else:
            status = "UNKNOWN_CONCLUSION"
        return {"key": key, "workflow": filename, "status": status, "latest": latest}
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as exc:
        return {"key": key, "workflow": filename, "status": "OBSERVATION_HOLD",
                "reason": type(exc).__name__, "latest": None}


def build_receipt(observations, *, now=None):
    now = now or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    by_key = {row["key"]: row for row in observations}
    proposals = []
    for key, row in by_key.items():
        if row["status"] in ("LATEST_RUN_FAILED", "LATEST_RUN_NON_SUCCESS",
                             "UNKNOWN_NO_MAIN_RUN", "UNKNOWN_CONCLUSION",
                             "OBSERVATION_HOLD"):
            proposals.append({
                "kind": "RECOVERY_OR_DIAGNOSTIC_REVIEW",
                "target": key,
                "reason": row["status"],
                "automatic_repair": False,
            })
    native = by_key.get("native_learning", {})
    proposals.append({
        "kind": "VERIFY_REAL_NATIVE_WEIGHT_UPDATE",
        "target": "native_learning",
        "reason": "WORKFLOW_SUCCESS_IS_NOT_TRAINING_PROOF",
        "required_evidence": [
            "training_executed=true",
            "method_admission=PASS",
            "checkpoint_sha256_before_and_after",
            "independent_MAAT_result",
            "SURVIVE_retention_result",
        ],
        "automatic_promotion": False,
    })
    recovery_rows = [by_key.get("recovery_" + role, {}) for role in "abc"] + [by_key.get("recovery_worker", {})]
    recovery_status = (
        "SENTINEL_CYCLES_OBSERVED"
        if recovery_rows and all(x.get("status") in ("LATEST_RUN_SUCCESS", "RUNNING_OR_QUEUED")
                                 for x in recovery_rows)
        else "SENTINEL_RECOVERY_REVIEW_REQUIRED"
    )
    body = {
        "schema": SCHEMA,
        "repository": REPO,
        "observed_at": now,
        "cycle": {
            "state_check": "COMPLETED_WITH_HOLDS" if any(
                x["status"] not in ("LATEST_RUN_SUCCESS", "RUNNING_OR_QUEUED")
                for x in observations
            ) else "OBSERVED",
            "recovery_monitor": recovery_status,
            "improvement_queue": proposals,
        },
        "observations": observations,
        "authority": {
            "workflow_dispatch": False,
            "source_write": False,
            "weight_write": False,
            "candidate_promotion": False,
            "sentinel_cas_recovery_owner": True,
            "maAT_and_survive_gates_unchanged": True,
        },
    }
    body["sha256"] = digest(body)
    return body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if os.environ.get("GITHUB_REPOSITORY") != REPO or os.environ.get("GITHUB_REF") != "refs/heads/main":
        raise SystemExit("MAINTENANCE_CYCLE_MAIN_REPOSITORY_ONLY")
    token = os.environ.get("GH_TOKEN", "")
    if len(token) < 16:
        raise SystemExit("MAINTENANCE_CYCLE_GH_TOKEN_MISSING")
    rows = [observe_workflow(key, filename, token)
            for key, filename in WORKFLOWS.items()]
    receipt = build_receipt(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, sort_keys=True,
                  indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "status": receipt["cycle"]["state_check"],
        "recovery_monitor": receipt["cycle"]["recovery_monitor"],
        "improvement_items": len(receipt["cycle"]["improvement_queue"]),
        "sha256": receipt["sha256"],
        "receipt": args.out,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
