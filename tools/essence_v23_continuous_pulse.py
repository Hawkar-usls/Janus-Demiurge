#!/usr/bin/env python3
"""ESSENCE v2.3: bounded GitHub-native continuous research coordination.

One short pulse can wake existing verified research / organogenesis workflows.
No permanent runner, no arbitrary code execution, no model or main mutation,
no cross-repository writes, no automatic scientific/production promotion.

The orchestration signal is source change + workflow history, not an assertion
that a new model or module has improved. The existing downstream gates retain
all authority. GitHub cron is best-effort, not a real-time guarantee.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

SCHEMA = "janus.essence.continuous_pulse/2.3"
BASE = "https://api.github.com/repos/"
TARGET = "Hawkar-usls/Janus-Demiurge"
MAX_DISPATCHES_PER_PULSE = 2
RETRY_BACKOFF = timedelta(hours=2)
DISPATCH_COOLDOWN = timedelta(minutes=35)
CLOCK_TOLERANCE = timedelta(minutes=5)


@dataclass(frozen=True)
class Lane:
    name: str
    workflow: str
    source_repo: str
    source_ref: str
    source_paths: tuple[str, ...]
    max_idle: timedelta
    dispatch_cooldown: timedelta = DISPATCH_COOLDOWN
    retry_backoff: timedelta = RETRY_BACKOFF

LANES = (
    Lane("memory_cortex_intake", "janus-memory-cortex-growth.yml",
         "Hawkar-usls/janus-meta-registry", "main", ("data",),
         timedelta(minutes=20), timedelta(minutes=20), timedelta(minutes=20)),
    Lane("missing_module_discovery", "janus-rex-need-discovery.yml",
         TARGET, "main", ("rex/lifecycle_runs", "rex/runs",
                          "rex/need_discovery_policy.json"),
         timedelta(hours=3)),
    Lane("self_module_proposals", "janus-self-module-actuator.yml",
         "Hawkar-usls/janus-meta-registry",
         "janus/native-self-memory-modular-organism-v1",
         ("JANUS/PATCHES/PROPOSALS",), timedelta(hours=6)),
    Lane("fresh_dated_training_source", "essence-v22-source-watch.yml",
         "Hawkar-usls/janus-meta-registry", "main", ("data",),
         timedelta(hours=6)),
    Lane("chronos_gravity_r32", "chronos-gravity-r32.yml",
         TARGET, "main", ("research/chronos/igs-r32.json",),
         timedelta(hours=24)),
    Lane("peer_lessons", "essence-peer-inbox-v13.yml",
         TARGET, "main", ("research/essence/peer_v13/inbox.json",),
         timedelta(hours=6)),
)

def iso(value):
    if not isinstance(value, str):
        raise ValueError("UNTRUSTED_TIMESTAMP")
    try:
        t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("UNTRUSTED_TIMESTAMP") from exc
    if t.tzinfo is None:
        raise ValueError("NAIVE_TIMESTAMP")
    return t.astimezone(timezone.utc)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def source_decision(lane, latest_changes, runs, *, now):
    """Pure, fail-closed orchestration; never uses untrusted workflow names."""
    if now.tzinfo is None:
        raise ValueError("NAIVE_CURRENT_TIME")
    for name, record in (("changes", latest_changes), ("runs", runs)):
        if type(record) is not list or len(record) > 8:
            raise ValueError("UNTRUSTED_" + name.upper())
    changes = []
    for c in latest_changes:
        if not isinstance(c, dict):
            raise ValueError("UNTRUSTED_SOURCE_COMMIT")
        source_sha = c.get("sha")
        date = c.get("commit", {}).get("committer", {}).get("date")
        if (not isinstance(source_sha, str) or len(source_sha) != 40
            or any(x not in "0123456789abcdef" for x in source_sha)):
            raise ValueError("UNPINNED_SOURCE_COMMIT")
        changes.append((iso(date), source_sha))
    if not changes:
        return {"lane": lane.name, "status": "HOLD_NO_SOURCE_COMMITS"}
    newest, source_sha = max(changes)
    if newest > now + CLOCK_TOLERANCE:
        return {"lane": lane.name, "status": "HOLD_FUTURE_SOURCE_TIME"}

    examined = []
    for run in runs:
        if not isinstance(run, dict) or run.get("head_branch") != "main":
            raise ValueError("UNTRUSTED_WORKFLOW_HISTORY")
        rid = run.get("id")
        status = run.get("status")
        conclusion = run.get("conclusion")
        if (type(rid) is not int or rid <= 0 or
            status not in ("queued", "requested", "waiting", "pending",
                           "in_progress", "completed") or
            (status == "completed" and conclusion not in
             ("success", "failure", "cancelled", "timed_out", "skipped",
              "action_required", "startup_failure", "neutral", "stale"))):
            raise ValueError("UNTRUSTED_WORKFLOW_HISTORY")
        created = iso(run.get("created_at"))
        if created > now + CLOCK_TOLERANCE:
            raise ValueError("FUTURE_RUN_CLOCK")
        examined.append((created, run))
    newest_run = max(examined, key=lambda x: x[0]) if examined else None
    evidence = {"lane": lane.name, "source_sha": source_sha,
                "latest_source_time": newest.isoformat(),
                "workflow": lane.workflow,
                "last_workflow_run": newest_run[1]["id"] if newest_run else None}
    if newest_run is not None:
        created, run = newest_run
        if any(r["status"] != "completed" for _, r in examined):
            return {**evidence, "status": "HOLD_WORKER_ALREADY_RUNNING"}
        # A fixed observing campaign is consumed once. Idle time does not create data.
        if lane.name == "chronos_gravity_r32" and newest <= created:
            return {**evidence, "status": ("HOLD_NO_NEW_INPUT" if run["conclusion"]=="success"
                                          else "HOLD_WORKER_RETRY_BACKOFF")}
        if now - created < lane.dispatch_cooldown:
            return {**evidence, "status": "HOLD_DISPATCH_COOLDOWN"}
        if run["conclusion"] != "success" and now - created < lane.retry_backoff:
            return {**evidence, "status": "HOLD_WORKER_RETRY_BACKOFF"}
        if (newest <= created and now - created < lane.max_idle
            and run["conclusion"] == "success"):
            return {**evidence, "status": "HOLD_NO_NEW_INPUT"}
    # The maximum idle check is a periodic fallback for backdated Git commits,
    # not proof of data novelty. Downstream actions must deduplicate again.
    return {**evidence, "status": "READY_EXISTING_GATED_WORKFLOW"}


def api_json(url, token, *, payload=None):
    if not token or len(token) > 4096:
        raise ValueError("MISSING_GITHUB_TOKEN")
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Authorization": "Bearer " + token,
        "User-Agent": "JANUS-ESSENCE-Pulse/2.3"
    }
    if payload is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, headers=headers,
                      data=canonical(payload) if payload is not None else None,
                      method="POST" if payload is not None else "GET")
    with urlopen(request, timeout=25) as response:
        if payload is not None:
            if response.status != 204:
                raise ValueError("DISPATCH_NOT_CONFIRMED_BY_API")
            return {}
        obj = json.load(response)
        if not isinstance(obj, (dict, list)):
            raise ValueError("UNTRUSTED_GITHUB_RESPONSE")
        return obj


def fetch_inputs(lane, token):
    changes = []
    for path in lane.source_paths:
        params = urlencode({"sha": lane.source_ref, "path": path, "per_page": 1})
        url = BASE + lane.source_repo + "/commits?" + params
        data = api_json(url, token)
        if not isinstance(data, list) or len(data) > 1:
            raise ValueError("UNTRUSTED_SOURCE_HISTORY")
        changes.extend(data)
    workflow = quote(lane.workflow, safe="")
    url = (BASE + TARGET + "/actions/workflows/" + workflow
           + "/runs?branch=main&per_page=5")
    data = api_json(url, token)
    if not isinstance(data, dict) or not isinstance(data.get("workflow_runs"), list):
        raise ValueError("UNTRUSTED_ACTION_HISTORY")
    return changes, data["workflow_runs"]


def plan(lane_inputs, *, now):
    """One pulse cannot spin up unbounded descendants."""
    decisions = []
    budget = MAX_DISPATCHES_PER_PULSE
    for lane in LANES:
        try:
            changes, runs = lane_inputs[lane.name]
            item = source_decision(lane, changes, runs, now=now)
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
            item = {"lane": lane.name, "status": "HOLD_UNTRUSTED_EVIDENCE",
                    "reason": type(error).__name__ + ": " + str(error)[:80]}
        if item["status"] == "READY_EXISTING_GATED_WORKFLOW":
            if budget:
                item["status"] = "DISPATCH_PLANNED"
                budget -= 1
            else:
                item["status"] = "HOLD_PULSE_CAPACITY"
        decisions.append(item)
    return decisions



def reflect(decisions):
    """Deterministic self-observation; proposals are NOT verified improvements.

    A HOLD blocks only its own lane, never unrelated research. Preserve
    negative evidence, do not fabricate novelty, and do not bypass gates.
    """
    remedies = {
        "HOLD_NO_SOURCE_COMMITS": "OBSERVE_SOURCE_HISTORY",
        "HOLD_NO_NEW_INPUT": "SEEK_INDEPENDENT_NEW_EVIDENCE",
        "HOLD_WORKER_ALREADY_RUNNING": "WAIT_FOR_EXISTING_WORKER",
        "HOLD_DISPATCH_COOLDOWN": "WAIT_FOR_COOLDOWN",
        "HOLD_WORKER_RETRY_BACKOFF": "REVIEW_PREVIOUS_FAILURE",
        "HOLD_UNTRUSTED_EVIDENCE": "AUDIT_PROVENANCE",
        "HOLD_SOURCE_FETCH_FAILED": "RESTORE_EVIDENCE_ACCESS",
        "HOLD_FUTURE_SOURCE_TIME": "AUDIT_TEMPORAL_BOUNDARY",
        "HOLD_PULSE_CAPACITY": "DEFER_WITHOUT_DUPLICATE_DISPATCH",
        "HOLD_DISPATCH_FAILED": "REVIEW_DISPATCH_FAILURE",
        "DISPATCH_REQUESTED_NOT_WORKER_PASS": "AWAIT_WORKER_RECEIPT",
        "DRY_RUN_ONLY": "NO_ACTION_DRY_RUN",
    }
    findings = []
    for item in decisions:
        status = item["status"]
        findings.append({
            "lane": item["lane"],
            "observed_status": status,
            "next_research_action": remedies.get(status, "REVIEW_LANE_RECEIPT"),
            "hypothesis_only": True,
            "source_sha": item.get("source_sha"),
            "last_workflow_run": item.get("last_workflow_run"),
        })
    return {
        "schema": "janus.essence.self_reflection/1",
        "findings": findings,
        "hold_is_global_stop": False,
        "candidate_admitted": False,
        "code_change_authorized": False,
        "model_promotion_authorized": False,
    }



def microkernel_relay(decisions):
    """Asynchronous receipt handoff without a global worker barrier.

    Research lineage: Meta Registry async microkernel cycle review R1,
    adaptive champion R1 and SURVIVE R6D. This is a data-only routing
    proposal, never a gradient packet or permission to modify another repo.
    """
    roles = {
        "memory_cortex_intake": "SENSE_MEMORY",
        "missing_module_discovery": "SENSE_MEMORY",
        "self_module_proposals": "CUSTODY_FEEDBACK",
        "fresh_dated_training_source": "AGENT_TRAIN",
        "peer_lessons": "CUSTODY_FEEDBACK",
        "chronos_gravity_r32": "AGENT_TRAIN",
    }
    packets = []
    for item in decisions:
        status = item["status"]
        packets.append({
            "lane": item["lane"],
            "microkernel_role": roles[item["lane"]],
            "source_sha": item.get("source_sha"),
            "last_workflow_run": item.get("last_workflow_run"),
            "observed_status": status,
            "handoff": ("AWAIT_IMMUTABLE_WORKER_RECEIPT"
                        if status == "DISPATCH_REQUESTED_NOT_WORKER_PASS"
                        else "REVIEW_LOCAL_EVIDENCE"),
            "admission": "HOLD_UNVERIFIED_WORKER_OUTPUT",
            "independent_receipt_required": True,
        })
    return {
        "schema": "janus.essence.async_microkernel_relay/1",
        "packets": packets,
        "local_lanes_independent": True,
        "global_receipt_barrier": False,
        "max_dispatches_unchanged": MAX_DISPATCHES_PER_PULSE,
        "exactly_once_training_claim": False,
        "gradient_updates": 0,
        "cross_repository_write_authorized": False,
        "champion_promotion_authorized": False,
    }



def adaptive_research_order(decisions):
    """Rank research follow-ups, without changing authorized dispatch order."""
    priority = {
        "HOLD_DISPATCH_FAILED": 0,
        "HOLD_SOURCE_FETCH_FAILED": 1,
        "HOLD_UNTRUSTED_EVIDENCE": 2,
        "HOLD_WORKER_RETRY_BACKOFF": 3,
        "DISPATCH_REQUESTED_NOT_WORKER_PASS": 4,
        "READY_EXISTING_GATED_WORKFLOW": 5,
        "HOLD_NO_NEW_INPUT": 6,
        "HOLD_NO_SOURCE_COMMITS": 7,
    }
    ordered = sorted(decisions, key=lambda x: (priority.get(x["status"], 8), x["lane"]))
    return {
        "schema": "janus.essence.adaptive_research_order/1",
        "method": "FROZEN_DETERMINISTIC_FAILURE_FIRST_BASELINE",
        "ranked_research": [
            {"lane": x["lane"], "observed_status": x["status"],
             "rank": i + 1, "source_sha": x.get("source_sha"),
             "last_workflow_run": x.get("last_workflow_run")}
            for i, x in enumerate(ordered)
        ],
        "dispatch_order_modified": False,
        "future_optimization_requires": [
            "PINNED_BASELINE", "PROSPECTIVE_COST_AND_OUTCOME",
            "INDEPENDENT_EVALUATION", "NEGATIVE_RESULT_RETENTION",
        ],
        "speedup_proven": False,
        "learning_updates": 0,
    }


def observe_lanes(token):
    """Overlap only GETs. Drain in policy order before the single writer."""
    inputs, failures = {}, {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {lane.name: pool.submit(fetch_inputs, lane, token) for lane in LANES}
        for name, future in pending.items():
            try:
                inputs[name] = future.result()
            except Exception as error:
                inputs[name] = ([], [])
                failures[name] = type(error).__name__
    return inputs, failures


def history_sample(lane, runs, now):
    """Main dispatch latency proxy, including queue. Never score lesson utility."""
    by_id = {}
    for r in runs:
        if (r.get("event") != "workflow_dispatch" or
                r.get("path") != ".github/workflows/" + lane.workflow or
                r.get("run_attempt") != 1 or r.get("status") != "completed" or
                r.get("head_branch") != "main" or
                r.get("conclusion") not in ("success", "failure", "timed_out")):
            continue
        pin = r.get("head_sha")
        if not isinstance(pin, str) or len(pin) != 40 or set(pin) - set("0123456789abcdef"):
            continue
        try:
            start, end = iso(r["created_at"]), iso(r["updated_at"])
        except (KeyError, ValueError, OverflowError):
            continue
        if not start < end <= now:
            continue
        sample = dict(id=r["id"], sha=pin, created=start.isoformat(),
                      finished=end.isoformat(), seconds=(end-start).total_seconds(),
                      outcome=r["conclusion"])
        if by_id.setdefault(r["id"], sample) != sample:
            return []
    return sorted(by_id.values(), key=lambda s: (s["created"], s["id"]))


def shadow_queue(decisions, inputs, now):
    """Freeze the alternative before POST. Keep Cortex and overdue lanes first."""
    rows = []
    for lane, item in zip(LANES, decisions):
        if "workflow" not in item:
            continue
        eligible = item["status"] in ("DISPATCH_PLANNED", "HOLD_PULSE_CAPACITY")
        runs = inputs[lane.name][1]
        history = history_sample(lane, runs, now)
        last = max((iso(r["created_at"]) for r in runs), default=None)
        overdue = last is None or now - last >= lane.max_idle
        tier = 0 if lane.name == "memory_cortex_intake" else 1 if overdue else 2
        # Compare rolling median with last observation using strictly earlier finishes.
        trials = []
        for target in history:
            prior = [s for s in history if s["finished"] < target["created"]]
            if len(prior) >= 3:
                actual = target["seconds"]
                trials.append(dict(target_id=target["id"], prior_ids=[s["id"] for s in prior],
                                   median_abs_error=abs(median(s["seconds"] for s in prior)-actual),
                                   last_abs_error=abs(prior[-1]["seconds"]-actual)))
        rows.append(dict(lane=lane.name, eligible=eligible, tier=tier, source_sha=item["source_sha"],
                         last_created=last.isoformat() if last else "",
                         samples=history, replay=trials,
                         median_seconds=median(s["seconds"] for s in history)
                         if len(history) >= 3 else None))
    ready = [r for r in rows if r["eligible"]]
    baseline = [r["lane"] for r in ready]
    # Never favor an observed lane over a cold start on incomplete cost evidence.
    calibrated = all(r["median_seconds"] is not None for r in ready if r["tier"] == 2)
    def priority(row):
        if row["tier"] == 1:
            return (1, row["last_created"])
        return (row["tier"], row["median_seconds"] if calibrated else 0)
    ranked = sorted(ready, key=priority)
    return dict(schema="janus.essence.shadow_queue/1", mode="OBSERVE_ONLY",
                head_sha=os.environ.get("GITHUB_SHA"), pulse_id=os.environ.get("GITHUB_RUN_ID"),
                cutoff=now.isoformat(), metric="created_to_updated_seconds",
                baseline=baseline, proposed=[r["lane"] for r in ranked],
                proposed_slots=[r["lane"] for r in ranked[:MAX_DISPATCHES_PER_PULSE]],
                rows=rows, speedup_proven=False, lesson_utility="UNKNOWN")


def run(*, token, do_dispatch, live=False):
    if not token or len(token) > 4096:
        raise ValueError("MISSING_OR_INVALID_GITHUB_TOKEN")
    event = os.environ.get("GITHUB_EVENT_NAME")
    trusted_event = event in ("push", "schedule", "workflow_dispatch")
    if event == "workflow_run":
        trusted_event = (
            os.environ.get("JANUS_PARENT_REPOSITORY") == TARGET and
            os.environ.get("JANUS_PARENT_BRANCH") == "main" and
            os.environ.get("JANUS_PARENT_EVENT") in ("push", "schedule", "workflow_dispatch") and
            os.environ.get("JANUS_PARENT_CONCLUSION") == "success" and
            os.environ.get("JANUS_PARENT_WORKFLOW") == "JANUS Beetle Memory Receiver")
    if do_dispatch and (os.environ.get("GITHUB_REF") != "refs/heads/main" or not trusted_event):
        raise ValueError("WRITE_DISPATCH_REQUIRES_MAIN_TRUSTED_EVENT")
    now = datetime.now(timezone.utc)
    inputs, source_failures = observe_lanes(token)
    decisions = plan(inputs, now=now)
    shadow = shadow_queue(decisions, inputs, now)
    queue = None
    ordered = decisions
    if live:
        from tools import be_my_baby as baby
        if not do_dispatch or os.environ.get("GITHUB_REPOSITORY") != TARGET:
            raise ValueError("LIVE_QUEUE_REQUIRES_TARGET_DISPATCH")
        baby.require(sha256(json.loads(baby.MANIFEST.read_text(encoding="utf-8"))) == baby.MANIFEST_SHA)
        parent = baby.restore(os.environ["GITHUB_RUN_ID"])
        queue = baby.choose(shadow, parent)
        ordered = baby.apply_queue(decisions, queue)
        queue["attempted"] = []
    dispatched = 0
    for item in ordered:
        if item["lane"] in source_failures:
            item["status"] = "HOLD_SOURCE_FETCH_FAILED"
            item["reason"] = source_failures[item["lane"]]
        if item["status"] != "DISPATCH_PLANNED":
            continue
        if not do_dispatch:
            item["status"] = "DRY_RUN_ONLY"
            continue
        if queue is not None:
            queue["attempted"].append(item["lane"])
        lane = next(x for x in LANES if x.name == item["lane"])
        try:
            url = BASE + TARGET + "/actions/workflows/" + quote(lane.workflow, safe="") + "/dispatches"
            api_json(url, token, payload={"ref": "main"})
            item["status"] = "DISPATCH_REQUESTED_NOT_WORKER_PASS"
            dispatched += 1
        except Exception as error:
            item["status"] = "HOLD_DISPATCH_FAILED"
            item["reason"] = type(error).__name__
    receipt = {
        "schema": SCHEMA,
        "checked_at_utc": now.isoformat(),
        "target": TARGET,
        "pulse_interval_expected_minutes": 15,
        "interval_guaranteed": False,
        "max_dispatched_workflows": MAX_DISPATCHES_PER_PULSE,
        "requested_dispatches": dispatched,
        "lanes": decisions,
        "shadow_queue": shadow,
        "self_reflection": reflect(decisions),
        "microkernel_relay": microkernel_relay(decisions),
        "adaptive_research_order": adaptive_research_order(decisions),
        "external_blind_improvement_proven": False,
        "module_candidate_is_trusted_code": False,
        "arbitrary_workflow_dispatch": False,
        "self_governance_override": False,
        "automatic_production_model_promotion": False,
        "automatic_merge": False,
        "main_code_changed_by_pulse": False
    }
    if queue is not None:
        receipt["live_queue"] = queue
        for packet in receipt["microkernel_relay"]["packets"]:
            packet["chronos"] = baby.timing_packet(queue["state"][packet["lane"]])
    receipt["receipt_sha256"] = sha256(receipt)
    return receipt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--live-queue", action="store_true")
    args = p.parse_args()
    destination = Path(args.out)
    if destination.exists():
        raise FileExistsError("IMMUTABLE_PULSE_RECEIPT")
    result = run(token=os.environ.get("GH_TOKEN", ""), do_dispatch=args.execute, live=args.live_queue)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False,
                                      sort_keys=True, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"schema": SCHEMA,
                      "requested_dispatches": result["requested_dispatches"],
                      "statuses": {x["lane"]: x["status"] for x in result["lanes"]},
                      "production_authority": False}))


if __name__ == "__main__":
    main()

