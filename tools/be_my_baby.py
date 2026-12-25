"""BE_MY_BABY: one offline continuity audit per existing ESSENCE pulse.

Only scheduler observations enter this sandbox. No dispatch, model write,
training, new timers or unbounded loops. The next scheduled pulse rechecks
all lanes. The redacted culture manifest is attribution only.
"""
import json
import os
from pathlib import Path
from statistics import mean

from tools.essence_v23_continuous_pulse import (
    LANES, MAX_DISPATCHES_PER_PULSE, SCHEMA, TARGET, canonical, iso, sha256,
)

MANIFEST = Path(__file__).with_suffix(".culture.json")
MANIFEST_SHA = "8ee433f8cd5dc9dc4db470ecc796c2fc097cb58ca10155f2d394b822abec447e"
SOURCE_RECORD_SHA = "0ea411ee422da3acaf3515484a92503a1cda26e0cd9e5c6ed459252d91d5773a"
ACTIONS = frozenset({
    "NO_OP", "REQUEST_SIM_STEP", "SAMPLE_BELIEF", "PROPOSE_OFFLINE_POLICY_UPDATE",
    "REQUEST_HUMAN_REVIEW", "SAFE_SHUTDOWN_SIM", "LOG_RISK_REPORT",
})
WAIT = {"HOLD_DISPATCH_COOLDOWN": "dispatch_cooldown",
        "HOLD_WORKER_RETRY_BACKOFF": "retry_backoff", "HOLD_NO_NEW_INPUT": "max_idle"}
REVIEW = {"HOLD_FUTURE_SOURCE_TIME", "HOLD_UNTRUSTED_EVIDENCE",
          "HOLD_SOURCE_FETCH_FAILED", "HOLD_DISPATCH_FAILED"}
OTHER = {"HOLD_WORKER_ALREADY_RUNNING", "HOLD_NO_SOURCE_COMMITS",
         "HOLD_PULSE_CAPACITY", "DISPATCH_REQUESTED_NOT_WORKER_PASS", "DRY_RUN_ONLY"}


def require(ok):
    if not ok:
        raise ValueError("INVALID_SANDBOX_INPUT")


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


def simulate(lane, status, row):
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
        boundary = (iso(row["last_created"]) + getattr(lane, WAIT[status])).isoformat()
        action = "SAMPLE_BELIEF"
    elif risk["capacity_deferred"]:
        action = "REQUEST_SIM_STEP"
    elif risk["await_worker"]:
        action = "LOG_RISK_REPORT"
    if belief["candidate"] == "MEDIAN" and action == "SAMPLE_BELIEF":
        action = "PROPOSE_OFFLINE_POLICY_UPDATE"
    return action, risk, belief, boundary


def audit(pulse, manifest, run_id, expected_sha):
    base = dict(module="BE_MY_BABY", policy_version="R1", github_run_id=run_id,
                mode="SANDBOX_ONLY", model_update_allowed=False, dispatch_allowed=False,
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
        trace = []
        for lane, obs in zip(LANES, pulse["lanes"]):
            valid = sha256(manifest) == MANIFEST_SHA
            require(valid)
            row = rows.get(lane.name, {})
            require(row.get("source_sha") == obs.get("source_sha"))
            status = obs["status"]
            action, risk, belief, boundary = simulate(lane, status, row)
            require(action in ACTIONS and action != "SAFE_SHUTDOWN_SIM")
            entry = dict(base, culture_record_id=manifest["record_id"],
                         manifest_integrity_ok=True, source_receipt_sha256=digest,
                         trace_id=f"{run_id}/{lane.name}", lane=lane.name, status=status,
                         observation_hash=sha256([obs, row]), belief_hash=sha256(belief),
                         risk_report_hash=sha256(risk), risk=risk, belief=belief, action=action,
                         gate_boundary_utc=boundary, next_check="NEXT_EXISTING_PULSE",
                         applied_policy="UNCHANGED", improvement_proven=False)
            trace.append(dict(entry, trace_sha256=sha256(entry)))
        return trace
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return [dict(base, action="SAFE_SHUTDOWN_SIM", applied_policy="UNCHANGED",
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
    if trace[0]["action"] == "SAFE_SHUTDOWN_SIM":
        raise SystemExit("BE_MY_BABY: SAFE_SHUTDOWN_SIM")
    print("BE_MY_BABY", [(x["lane"], x["action"]) for x in trace])


if __name__ == "__main__":
    main()
