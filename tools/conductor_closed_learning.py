"""Return source-bound Champion League outcomes to the existing Conductor."""

import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

STATE = Path("demiurge/conductor/state")
R1 = STATE / "CHAMPION_LEAGUE_BIDIRECTIONAL_R1" / "f564076b04c0373b75524069a5e2b53fb47c4f3e5ec52c872ed522137d1d61e9"
R2 = STATE / "CHAMPION_LEAGUE_ASYNC_R2" / "770dcc83066be3077bbaf1d0c469f3b95094af00d27fad63172404a8b5a68708"
INTAKE = STATE / "EPISTEMIC_ASSIMILATION_R2"
FEEDBACK = STATE / "CLOSED_LEARNING_FEEDBACK_R1"
ACCEPTANCE = (
    "https://github.com/Hawkar-usls/janus-meta-registry/blob/"
    "35467c6f189cf677a46daad80488d9b4d6c353e5/"
    "data/JANUS-THREE-CLOSED-LEARNING-CYCLES-R1-ACCEPTANCE-2026-12-13.json"
)
AGENTS = ("CHAMPION", "SCOUT_GENESIS_17", "SCOUT_HRAIN_02")
ARMS = ("OWN", "SELECTIVE_DONOR")
HEX = re.compile(r"[0-9a-f]{64}")
RUN = re.compile(r"[1-9][0-9]{0,23}")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    # Same JSON seal as temporal_address, with no Linux-only locking dependency.
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def sealed(record):
    return {**record, "sha256": digest(record)}


def verify(record):
    require(type(record) is dict, "RECEIPT_OBJECT")
    require(record.get("sha256") == digest({k: v for k, v in record.items() if k != "sha256"}), "RECEIPT_SEAL")
    require(record.get("authority") is False, "RECEIPT_AUTHORITY")


def loss(value):
    require(type(value) in (float, int) and math.isfinite(value) and value > 0, "TARGET_LOSS")
    return value


def matched_feedback(prior, plan, result, intake):
    for receipt in (prior, plan, result, intake):
        verify(receipt)
    require(
        prior.get("schema") == "janus.champion_league.bidirectional.r1.result"
        and plan.get("schema") == "janus.champion_league.async.r2.plan"
        and result.get("status") == "MATCHED_ASYNC_TRAINING_COMPLETE__INDEPENDENT_SKILL_HOLD"
        and prior["sha256"] == R2.name == plan["source"] == result["source"]
        and plan["sha256"] == result["plan"]
        and prior["champion"] == plan["champion"]
        and prior["production_promotion"] is result["production_promotion"] is False,
        "LEAGUE_LINEAGE",
    )
    steps = plan["steps"]
    require(
        type(steps) is int and steps > 0 and plan["arms"] == list(ARMS)
        and result["exact_serial_parallel"] is True
        and result["unique_research_updates"] == len(AGENTS) * len(ARMS) * steps
        and result["benchmark_replay_updates"] == result["unique_research_updates"]
        and result["physical_updates"] == result["unique_research_updates"] * 2,
        "LEAGUE_ACCOUNTING",
    )
    operations, decisions = set(), {}
    for agent in AGENTS:
        inherited = prior["rows"][agent]["SELECTIVE_DONOR"]
        require(plan["parents"][agent] == inherited["tensor"], "AGENT_PARENT")
        require(plan["archives"][agent] == inherited["archive"]["sha256"], "AGENT_ARCHIVE")
        serial = result["modes"]["serial"]["workers"][agent]
        parallel = result["modes"]["parallel"]["workers"][agent]
        for worker in (serial, parallel):
            verify(worker)
            require(worker["agent"] == agent and worker["plan"] == plan["sha256"], "WORKER_LINEAGE")
        rows = parallel["rows"]
        require(rows == serial["rows"] and set(rows) == set(ARMS), "MATCHED_WORKERS")
        batches = [row["batch"] for row in plan["batches"][agent]]
        require(len(batches) == steps and len(set(batches)) == steps, "MATCHED_BATCH_PLAN")
        for arm, row in rows.items():
            require(
                type(row["updates"]) is int and row["updates"] == steps
                and row["optimizer_steps"] == inherited["optimizer_steps"] + steps
                and HEX.fullmatch(row["tensor"]) and row["tensor"] != inherited["tensor"]
                and [item["batch_sha256"] for item in row["trace"]] == batches,
                "MATCHED_UPDATE_TRACE",
            )
            operation = digest({"plan": plan["sha256"], "recipient": agent, "arm": arm, "parent": inherited["tensor"]})
            require(row["operation"] == operation and operation not in operations, "OPERATION_REPLAY")
            operations.add(operation)
        own, transfer = (rows[arm] for arm in ARMS)
        own_loss, transfer_loss = loss(own["target_loss"]), loss(transfer["target_loss"])
        gain = (own_loss - transfer_loss) / own_loss
        recorded = result["feedback"][agent]
        require(
            recorded["relative_gain_vs_own"] == gain
            and recorded["retention"] is transfer["retention"]
            and recorded["donor_steps"] == transfer["donor_steps"],
            "RECORDED_FEEDBACK_MISMATCH",
        )
        passed = gain > 0 and transfer["retention"] is True and transfer["donor_steps"] > 0
        decisions[agent] = {"relative_gain_vs_own": gain, "retention": transfer["retention"],
                            "screen_pass": passed, "operation": transfer["operation"]}

    require(intake.get("schema") == "janus.epistemic.assimilation.r2.intake.v1", "INTAKE_SCHEMA")
    groups = len(intake["groups"])
    require(groups <= 12, "INTAKE_GROUP_BOUND")
    blocked = [agent for agent, row in decisions.items() if not row["screen_pass"]]
    return sealed({
        "schema": "janus.champion_league.training_feedback.r1",
        "acceptance": ACCEPTANCE, "champion": prior["champion"],
        "league_result": result["sha256"], "intake_receipt": intake["sha256"],
        "agent_feedback": decisions, "blocked_transfer_recipients": blocked,
        "transfer_status": "HOLD_MATCHED_AGENT_RESULT" if blocked else "HOLD_INDEPENDENT_REVIEW",
        "prospective_groups": groups, "prospective_status": intake["status"],
        "independent_exam": False, "production_promotion": False,
        "complete_cycles_credited": 0, "new_gradient_updates": 0, "authority": False,
        "feedback_scope": "EXACT_HISTORICAL_MATCHED_LEAGUE_ONLY",
        "next_action": "REQUIRE_FRESH_INDEPENDENT_TASK_AND_MATCHED_CONTROLS",
    })


def published(path):
    raw = subprocess.check_output(["git", "show", f"HEAD:{path.as_posix()}"], timeout=15,
                                  stderr=subprocess.DEVNULL)
    require(0 < len(raw) <= 1_000_000, "RECEIPT_SIZE")
    return json.loads(raw)


def native_feedback(champion):
    """Read the last durable decision for this exact incumbent, if available."""
    try:
        result = published(FEEDBACK / "latest.json")
    except subprocess.CalledProcessError:
        return None
    verify(result)
    require(result["schema"] == "janus.champion_league.training_feedback.r1"
            and result["production_promotion"] is False
            and result["complete_cycles_credited"] == 0, "FEEDBACK_SCHEMA")
    if result["champion"] != champion:
        return None
    out = {key: result[key] for key in (
        "sha256", "league_result", "blocked_transfer_recipients",
        "transfer_status", "prospective_groups", "prospective_status", "feedback_scope", "next_action",
    )}
    # Separate candidate stream. The existing method-admission receipt carries
    # its identity, not labels, and never grants training or promotion.
    try:
        live = published(STATE / "LIVE_EXPERIENCE_INTAKE_R1" / "latest.json")
        from tools.beacon_external_receiver import check
        check(live)
        require(live["schema"] == "janus.live_experience.intake.r1"
                and live["authority"] is False and live["training_admitted"] is False
                and live["independent_exam"] is False
                and live["candidate_groups"] == len(live["roots"]) <= 256
                and live["candidate_tasks"] == sum(x["tasks"] for x in live["roots"]), "LIVE_INTAKE")
        out["live_experience_candidates"] = {k: live[k] for k in ("sha256", "candidate_groups", "candidate_tasks", "status", "training_admitted")}
    except (subprocess.CalledProcessError, ValueError, KeyError, TypeError, OSError):
        pass
    return out


def main():
    require(os.environ.get("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
            and os.environ.get("GITHUB_REF") == "refs/heads/main", "SCOPE")
    run, attempt = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    require(RUN.fullmatch(run) and RUN.fullmatch(attempt), "RUN_ID")
    intake = INTAKE / "train-ready.json"
    if not intake.is_file():
        intake = INTAKE / f"{run}-{attempt}.json"
    if not intake.is_file():
        print("CLOSED_LEARNING_FEEDBACK HOLD_NO_CURRENT_INTAKE")
        return
    raw = intake.read_bytes()
    require(0 < len(raw) <= 1_000_000, "INTAKE_SIZE")
    report = matched_feedback(published(R1 / "result.json"), published(R2 / "plan.json"),
                              published(R2 / "result.json"), json.loads(raw))
    path = FEEDBACK / f"{run}-{attempt}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    latest = FEEDBACK / "latest.json"
    if latest.is_file():
        previous = json.loads(latest.read_bytes())
        verify(previous)
        keys = ("league_result", "prospective_status", "prospective_groups",
                "agent_feedback", "next_action")
        if all(previous.get(key) == report[key] for key in keys):
            print("CLOSED_LEARNING_FEEDBACK UNCHANGED", previous["sha256"])
            return
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    pending = latest.with_suffix(".tmp")
    pending.write_bytes(path.read_bytes())
    pending.replace(latest)
    print("CLOSED_LEARNING_FEEDBACK", report["transfer_status"],
          f"{report['prospective_groups']}/12", ",".join(report["blocked_transfer_recipients"]))


if __name__ == "__main__":
    main()
