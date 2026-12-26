"""BE_MY_BABY: live scheduling within ESSENCE eligibility and capacity gates.
The attribution manifest remains excluded from timing, learning and ranking.
"""
import hashlib
import io
import subprocess
import zipfile
import json
import os
from pathlib import Path
from statistics import mean, median

from tools.essence_v23_continuous_pulse import (
    LANES, MAX_DISPATCHES_PER_PULSE, SCHEMA, TARGET, canonical, iso, sha256,
)

MANIFEST = Path(__file__).with_suffix(".culture.json")
MANIFEST_SHA = "8ee433f8cd5dc9dc4db470ecc796c2fc097cb58ca10155f2d394b822abec447e"
SOURCE_RECORD_SHA = "0ea411ee422da3acaf3515484a92503a1cda26e0cd9e5c6ed459252d91d5773a"
ACTIONS = frozenset({
    "NO_OP", "DEFER_CAPACITY", "WAIT_FOR_GATE", "RECORD_TIMING_GAIN",
    "REQUEST_HUMAN_REVIEW", "STOP_QUEUE_AUDIT", "LOG_RISK_REPORT",
})
WAIT = {"HOLD_DISPATCH_COOLDOWN": "dispatch_cooldown",
        "HOLD_WORKER_RETRY_BACKOFF": "retry_backoff", "HOLD_NO_NEW_INPUT": "max_idle"}
REVIEW = {"HOLD_FUTURE_SOURCE_TIME", "HOLD_UNTRUSTED_EVIDENCE",
          "HOLD_SOURCE_FETCH_FAILED", "HOLD_DISPATCH_FAILED"}
OTHER = {"HOLD_WORKER_ALREADY_RUNNING", "HOLD_NO_SOURCE_COMMITS",
         "HOLD_PULSE_CAPACITY", "DISPATCH_REQUESTED_NOT_WORKER_PASS", "DRY_RUN_ONLY"}


def require(ok):
    if not ok:
        raise ValueError("INVALID_QUEUE_INPUT")


WORKFLOW = "essence-v23-continuous-pulse.yml"
POLICY = "BE_MY_BABY/R2"


def github(path):
    # Only fixed Actions REST routes. gh handles the artifact redirect.
    return subprocess.check_output(
        ["gh", "api", f"repos/{TARGET}/actions/{path}"], timeout=25)


def restore(run_id):
    """Read a completed main pulse, never a PR artifact or arbitrary ref."""
    history = json.loads(github(f"workflows/{WORKFLOW}/runs?branch=main&status=success&per_page=30"))
    for run in history["workflow_runs"]:
        rid = run["id"]
        if not (type(rid) is int and 0 < rid < int(run_id) and
                run["head_branch"] == "main" and run["conclusion"] == "success" and
                run["path"] == ".github/workflows/" + WORKFLOW and
                run["head_repository"]["full_name"] == TARGET and
                run["event"] in {"push", "workflow_dispatch", "schedule", "workflow_run"}):
            continue
        artifacts = json.loads(github(f"runs/{rid}/artifacts"))["artifacts"]
        matches = [a for a in artifacts if a["name"] == f"essence-v23-pulse-{rid}"]
        if not matches:
            continue
        require(len(matches) == 1)
        a = matches[0]
        if a["expired"]:
            break
        require(type(a["id"]) is int and a["size_in_bytes"] <= 1048576)
        raw = github(f"artifacts/{a['id']}/zip")
        require(a["digest"] == "sha256:" + hashlib.sha256(raw).hexdigest())
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            require(z.namelist() == ["pulse-v23.json"] and
                    z.infolist()[0].file_size <= 2097152)
            receipt = json.loads(z.read("pulse-v23.json"))
        digest = receipt.pop("receipt_sha256")
        require(sha256(receipt) == digest and receipt["target"] == TARGET and
                receipt["schema"] == SCHEMA)
        q = receipt["shadow_queue"]
        require(q["pulse_id"] == str(rid) and q["head_sha"] == run["head_sha"] and
                q["cutoff"] == receipt["checked_at_utc"])
        previous = receipt.get("live_queue")
        if previous is None:
            # Bootstrap directly from the last R1 observations.
            previous = choose(q, None)
        # Accept the pre-R3.2 state only together with its exact historical lane list.
        expected = {lane.name for lane in LANES}
        keys = set(previous["state"])
        legacy = expected - {"chronos_gravity_r32"}
        if keys != expected:
            require(keys == legacy and [x["lane"] for x in receipt["lanes"]] ==
                    [lane.name for lane in LANES if lane.name in legacy])
        require(previous["policy"] == POLICY and previous["state_sha256"] == sha256(previous["state"]))
        return dict(run_id=str(rid), head_sha=run["head_sha"], receipt_sha256=digest,
                    cutoff=q["cutoff"], sealed_at=run["updated_at"], state=previous["state"])
    return None


def timing_packet(state):
    timing=state["timing"]
    return dict(schema="chronos.internal.r33",authority=False,clock_sha256=sha256(timing),
                state_sha256=sha256(state),status=timing["status"],unit="seconds",
                queue=state.get("r34",{}).get("forecast"),observations=len(state["timeline"]),scored=timing["scored"],
                reversal=timing["descriptor"],forecast=timing["pending"])


def clock_learning(old, samples, cutoff):
    """Shadow only. Lag is measured in completed runs, both signals in seconds."""
    from tools.chronos_inversions import describe
    history=list(old.get("timeline", []))
    learned=old.get("timing", {})
    costs={k:list(v) for k,v in learned.get("costs", {}).items()}
    pending=learned.get("pending")
    seen=learned.get("scored",0)
    for s in sorted(samples,key=lambda row:row["id"]):
        if s["id"]<=old.get("cursor",0) or s["outcome"]!="success" or not s.get("finished"):
            continue
        start,end=iso(s["created"]),iso(s["finished"])
        if end<=start or (history and start<=iso(history[-1]["created"])):
            continue
        seconds=(end-start).total_seconds()
        require(seconds==s["seconds"])
        if pending and cutoff and start>iso(cutoff):
            errors=[abs(seconds-pending[k]) for k in ("last","median")]
            key=pending["context"]
            costs[key]=(costs.get(key,[])+[errors])[-16:]
            seen+=1
            pending=None
        history.append({k:s[k] for k in ("id","created","finished","seconds","sha")})
    history=history[-39:]
    desc=None
    if len(history)==39:
        gaps={i:(iso(b["created"])-iso(a["created"])).total_seconds()
              for i,(a,b) in enumerate(zip(history,history[1:]))}
        duration={i:x["seconds"] for i,x in enumerate(history[1:])}
        desc=describe({"duration":duration,"interval":gaps},"duration","interval",37)
        context="".join(str(int(desc[k])) for k in ("flip","polarity","turn"))
        evidence=costs.get(context,[])
        method="median" if sum(a-b for a,b in evidence)>0 else "last"
        pending=dict(context=context,last=duration[37],median=median(list(duration.values())[-16:]),
                     method=method,after=history[-1]["id"])
    return dict(timeline=history,timing=dict(status="SHADOW" if desc else "HOLD_HISTORY",
                authority=False,unit="seconds",lag="one successful dispatch",descriptor=desc,
                costs=costs,scored=seen,pending=pending))


def update_lane(old, samples, cutoff):
    """Score a frozen prediction once against the next observed success."""
    history = list(old.get("history", []))
    scores = list(old.get("scores", []))
    cursor = old.get("cursor", 0)
    failures = old.get("failures", 0)
    forecast = old.get("forecast", {})
    added = []
    for s in sorted(samples, key=lambda x: x["id"]):
        if s["id"] <= cursor:
            continue
        cursor = s["id"]
        added.append(cursor)
        if s["outcome"] != "success":
            failures += 1
            continue
        actual = s["seconds"]
        if "MEDIAN" in forecast and iso(s["created"]) > iso(cutoff):
            scores.append(dict(target=cursor, last=abs(actual-forecast["LAST"]),
                               median=abs(actual-forecast["MEDIAN"])))
            forecast = {}
        history.append(dict(id=cursor, seconds=actual))
    history, scores = history[-16:], scores[-16:]
    forecast = {}
    if history:
        forecast["LAST"] = history[-1]["seconds"]
    if len(history) >= 3:
        forecast["MEDIAN"] = median(x["seconds"] for x in history)
    method = old.get("method", "LAST")
    if scores:
        delta = sum(x["median"]-x["last"] for x in scores)
        if delta:
            method = "MEDIAN" if delta < 0 else "LAST"
    return dict(**clock_learning(old, samples, cutoff), history=history, scores=scores, cursor=cursor, failures=failures,
                forecast=forecast, method=method, added=added,
                deferred=old.get("deferred", 0))


def choose(q, parent):
    old = parent["state"] if parent else {}
    if parent:
        require(iso(parent["cutoff"]) < iso(q["cutoff"]))
    rows = {row["lane"]: row for row in q["rows"]}
    state = {lane.name: update_lane(old.get(lane.name, {}),
                                    rows.get(lane.name, {}).get("samples", []),
                                    parent["sealed_at"] if parent else None)
             for lane in LANES}
    ready = [lane.name for lane in LANES if rows.get(lane.name, {}).get("eligible")]
    require(ready == q["baseline"])
    def priority(name):
        row, s = rows[name], state[name]
        # Protect Cortex, then overdue/cold lanes. Capacity debt wins within
        # each tier. Unknown costs get a first observation, not a success label.
        return (row["tier"], -s["deferred"],
                row["last_created"] if row["tier"] == 1 else "",
                s["forecast"].get(s["method"], 0))
    from tools.chronos_queue import route
    routing = route(sorted(ready, key=priority), rows, state, parent, q["cutoff"])
    order = routing["order"]
    selected = order[:MAX_DISPATCHES_PER_PULSE]
    for name in ready:
        state[name]["deferred"] = 0 if name in selected else state[name]["deferred"] + 1
    return dict(policy=POLICY, mode="LIVE", chronos=routing, order=order, selected=selected,
                baseline=ready, changed=selected != ready[:MAX_DISPATCHES_PER_PULSE],
                parent={k: v for k, v in parent.items() if k != "state"} if parent else None,
                state=state, state_sha256=sha256(state), speedup_proven=False,
                model_weights_updated=False)


def apply_queue(decisions, queue):
    """Only exchange capacity among already eligible lanes. Never admit a HOLD."""
    ready = [item for item in decisions if item["status"] in
             {"DISPATCH_PLANNED", "HOLD_PULSE_CAPACITY"}]
    names = [x["lane"] for x in ready]
    require(names == queue["baseline"] and sorted(names) == sorted(queue["order"]))
    selected = queue["selected"]
    require(selected == queue["order"][:MAX_DISPATCHES_PER_PULSE] and
            ("memory_cortex_intake" not in names or selected[0] == "memory_cortex_intake"))
    for item in ready:
        item["status"] = ("DISPATCH_PLANNED" if item["lane"] in selected
                          else "HOLD_PULSE_CAPACITY")
    return sorted(decisions, key=lambda x: selected.index(x["lane"])
                  if x["lane"] in selected else len(selected))


def estimate(row):
    """Compare timing errors only. Retain ties and losses. Never count wins as utility."""
    trials = row.get("replay", [])
    require(type(trials) is list and len(trials) <= 5)
    if not trials:
        return {"pairs": 0, "candidate": "UNKNOWN"}
    require(len({x["target_id"] for x in trials}) == len(trials))
    for x in trials:
        require(x["target_id"] not in x["prior_ids"])
        for k in ("median_abs_error", "last_abs_error"):
            require(type(x[k]) in (float, int) and 0 <= x[k] < float("inf"))
    last = mean(x["last_abs_error"] for x in trials)
    med = mean(x["median_abs_error"] for x in trials)
    return {"pairs": len(trials), "last_mae_s": last, "median_mae_s": med,
            "candidate": "MEDIAN" if med < last else "LAST" if last < med else "TIE"}


def describe_lane(lane, status, row):
    require(status in REVIEW | OTHER | set(WAIT))
    risk = {"review": status in REVIEW, "capacity_deferred": status == "HOLD_PULSE_CAPACITY",
            "await_worker": status in {"HOLD_WORKER_ALREADY_RUNNING",
                                       "DISPATCH_REQUESTED_NOT_WORKER_PASS"}}
    belief = estimate(row)
    action = "NO_OP"
    boundary = None
    if status in REVIEW:
        action = "REQUEST_HUMAN_REVIEW"
    elif status in WAIT:
        # NO_NEW_INPUT may also wake on a new commit before idle fallback.
        if lane.name != "chronos_gravity_r32":
            boundary = (iso(row["last_created"]) + getattr(lane, WAIT[status])).isoformat()
        action = "WAIT_FOR_GATE"
    elif risk["capacity_deferred"]:
        action = "DEFER_CAPACITY"
    elif risk["await_worker"]:
        action = "LOG_RISK_REPORT"
    if belief["candidate"] == "MEDIAN" and action == "WAIT_FOR_GATE":
        action = "RECORD_TIMING_GAIN"
    return action, risk, belief, boundary


def audit(pulse, manifest, run_id, expected_sha):
    base = dict(module="BE_MY_BABY", policy_version="R2", github_run_id=run_id,
                mode="LIVE_AUDIT" if "live_queue" in pulse else "READ_ONLY", model_update_allowed=False, dispatch_allowed=False,
                human_approval_id=None, native_learning_allowed=False,
                culture_record_sha256=SOURCE_RECORD_SHA, manifest_sha256=MANIFEST_SHA)
    valid = False
    try:
        valid = sha256(manifest) == MANIFEST_SHA
        require(valid)
        digest = pulse["receipt_sha256"]
        require(digest == sha256({k: v for k, v in pulse.items() if k != "receipt_sha256"}))
        q = pulse["shadow_queue"]
        require(pulse["schema"] == SCHEMA and pulse["target"] == TARGET and
                q["mode"] == "OBSERVE_ONLY" and q["pulse_id"] == run_id and
                q["head_sha"] == expected_sha and q["cutoff"] == pulse["checked_at_utc"])
        require([x["lane"] for x in pulse["lanes"]] == [lane.name for lane in LANES])
        count = sum(x["status"] == "DISPATCH_REQUESTED_NOT_WORKER_PASS" for x in pulse["lanes"])
        require(count == pulse["requested_dispatches"] <= MAX_DISPATCHES_PER_PULSE)
        rows = {r["lane"]: r for r in q["rows"]}
        require(len(rows) == len(q["rows"]) and rows.keys() <= {lane.name for lane in LANES})
        live = pulse.get("live_queue")
        if live is not None:
            if "chronos" in live:
                routing=live["chronos"]
                require(routing["order"]==live["order"] and
                        sorted(routing["baseline"])==sorted(live["order"]))
                if routing["applied"]:
                    require(routing["pairs"][routing["applied"]][1]=="PASS")
                else:
                    require(routing["baseline"]==live["order"])
            relay=pulse.get("microkernel_relay")
            if relay and any("timing" in state for state in live["state"].values()):
                packets=relay["packets"]
                require([x["lane"] for x in packets]==[x.name for x in LANES])
                for packet in packets:
                    require(packet["chronos"]==timing_packet(live["state"][packet["lane"]]))
            require(live["policy"] == POLICY and live["state_sha256"] == sha256(live["state"]))
            actual = [x["lane"] for x in pulse["lanes"] if x["status"] in
                      {"DISPATCH_REQUESTED_NOT_WORKER_PASS", "HOLD_DISPATCH_FAILED"}]
            require(sorted(actual) == sorted(live["selected"]) and
                    live["attempted"] == live["selected"] and
                    live["selected"] == live["order"][:MAX_DISPATCHES_PER_PULSE])
        trace = []
        for lane, obs in zip(LANES, pulse["lanes"]):
            valid = sha256(manifest) == MANIFEST_SHA
            require(valid)
            row = rows.get(lane.name, {})
            require(row.get("source_sha") == obs.get("source_sha"))
            status = obs["status"]
            action, risk, belief, boundary = describe_lane(lane, status, row)
            require(action in ACTIONS and action != "STOP_QUEUE_AUDIT")
            entry = dict(base, culture_record_id=manifest["record_id"],
                         manifest_integrity_ok=True, source_receipt_sha256=digest,
                         trace_id=f"{run_id}/{lane.name}", lane=lane.name, status=status,
                         observation_hash=sha256([obs, row]), belief_hash=sha256(belief),
                         risk_report_hash=sha256(risk), risk=risk, belief=belief, action=action,
                         gate_boundary_utc=boundary, next_check="NEXT_EXISTING_PULSE",
                         applied_policy=POLICY if live else "UNCHANGED", improvement_proven=False,
                         selected=bool(live and lane.name in live["selected"]),
                         scheduler_state=live["state"][lane.name] if live else None)
            trace.append(dict(entry, trace_sha256=sha256(entry)))
        return trace
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return [dict(base, action="STOP_QUEUE_AUDIT", applied_policy="UNCHANGED",
                     manifest_integrity_ok=valid)]


def main():
    path = Path("runtime/essence")
    def read(file):
        try:
            return json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    trace = audit(read(path / "pulse-v23.json"), read(MANIFEST),
                  os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_SHA"])
    with (path / "audit_trace.jsonl").open("xb") as output:
        for entry in trace:
            output.write(canonical(entry) + b"\n")
    if trace[0]["action"] == "STOP_QUEUE_AUDIT":
        raise SystemExit("BE_MY_BABY: STOP_QUEUE_AUDIT")
    print("BE_MY_BABY", [(x["lane"], x["action"]) for x in trace])


if __name__ == "__main__":
    main()
