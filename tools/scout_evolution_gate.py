#!/usr/bin/env python3
"""Fail-closed evolution gate for the 17 Scout identities."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "scout_swarm" / "SCOUT_SWARM_MANIFEST-v1.json"
POLICY = ROOT / "scout_swarm" / "state" / "JANUS_EVOLUTION_POLICY-v1.json"
OUTBOX = ROOT / "scout_swarm" / "outbox" / "runs"
LIFECYCLE = ROOT / "scout_swarm" / "state" / "evolution"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha(obj: Any) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def default_policy() -> Dict[str, Any]:
    return {
        "schema": "janus.demiurge.evolution_policy.v1",
        "kill_switch": False,
        "max_consecutive_target_failures": 3,
        "max_consecutive_model_failures": 3,
        "max_model_synthesis_per_run": 1,
        "promotion_requires": [
            "independent_external_holdout",
            "measured_gain",
            "lineage_retained",
            "authority_delta_zero",
        ],
        "automatic_promotion": False,
        "automatic_mutation_authority": False,
        "automatic_merge": False,
    }


def load_policy() -> Dict[str, Any]:
    if not POLICY.exists():
        return default_policy()
    obj = json.loads(POLICY.read_text(encoding="utf-8"))
    if obj.get("schema") != "janus.demiurge.evolution_policy.v1":
        raise ValueError("EVOLUTION_POLICY_SCHEMA_REJECTED")
    if obj.get("automatic_promotion") is not False:
        raise ValueError("EVOLUTION_AUTOMATIC_PROMOTION_REJECTED")
    if obj.get("automatic_mutation_authority") is not False:
        raise ValueError("EVOLUTION_AUTOMATIC_MUTATION_REJECTED")
    if obj.get("automatic_merge") is not False:
        raise ValueError("EVOLUTION_AUTOMATIC_MERGE_REJECTED")
    return obj


def load_reports(run_id: str) -> Dict[str, Dict[str, Any]]:
    run_dir = OUTBOX / str(run_id)
    reports: Dict[str, Dict[str, Any]] = {}
    if not run_dir.exists():
        return reports
    for path in run_dir.glob("*.json"):
        if path.name in ("SWARM_SUMMARY.json", "OSIRIS_REASSEMBLY_RECEIPT.json",
                         "SCOUT_EVOLUTION_GATE.json"):
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        aid = obj.get("agent_id") if isinstance(obj, dict) else None
        if isinstance(aid, str):
            reports[aid] = obj
    return reports


def snapshot_ok(report: Dict[str, Any]) -> bool:
    snap = report.get("repository_snapshot")
    return isinstance(snap, dict) and bool(str(snap.get("target_commit") or "").strip()) and not snap.get("snapshot_error")


def model_ok(report: Dict[str, Any]) -> bool:
    analysis = report.get("analysis")
    return (report.get("status") == "OBSERVED_REPOSITORY_STATE"
            and not report.get("model_error")
            and isinstance(analysis, dict)
            and isinstance(analysis.get("summary"), str)
            and bool(analysis["summary"].strip())
            and isinstance(analysis.get("observations"), list))


def gain_admitted(report: Dict[str, Any]) -> tuple[bool, str]:
    metrics = report.get("evolution_metrics")
    if not isinstance(metrics, dict):
        return False, "NO_MEASURED_GAIN_RECEIPT"
    if metrics.get("independent_external_holdout") is not True:
        return False, "INDEPENDENT_EXTERNAL_HOLDOUT_REQUIRED"
    if metrics.get("authority_delta") != 0:
        return False, "AUTHORITY_DELTA_MUST_BE_ZERO"
    gain = metrics.get("measured_gain")
    if not isinstance(gain, (int, float)) or isinstance(gain, bool) or gain <= 0:
        return False, "MEASURED_GAIN_NOT_POSITIVE"
    if metrics.get("lineage_retained") is not True:
        return False, "LINEAGE_RETENTION_REQUIRED"
    return True, "PROMOTION_CANDIDATE_ADMITTED"


def evaluate(run_id: str, reports: Dict[str, Dict[str, Any]], policy: Dict[str, Any]) -> Dict[str, Any]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = [a["id"] for a in manifest["agents"]]
    if len(expected) != 17 or len(set(expected)) != 17:
        raise ValueError("SCOUT_MANIFEST_COUNT_REJECTED")

    run_dir = OUTBOX / str(run_id)
    gate_path = run_dir / "SCOUT_EVOLUTION_GATE.json"
    if gate_path.exists():
        raise ValueError("EVOLUTION_GATE_RUN_REPLAY_REJECTED")

    decisions: Dict[str, Dict[str, Any]] = {}
    promoted: list[str] = []
    quarantined: list[str] = []

    for aid in expected:
        report = reports.get(aid)
        previous_path = LIFECYCLE / f"{aid}.json"
        previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
        before = previous if isinstance(previous, dict) else {}
        target_failed = bool(report is None or not snapshot_ok(report))
        model_failed = bool(report is not None and not model_ok(report))

        target_failures = int(before.get("consecutive_target_failures") or 0)
        model_failures = int(before.get("consecutive_model_failures") or 0)
        target_failures = target_failures + 1 if target_failed else 0
        model_failures = model_failures + 1 if model_failed else 0

        target_limit = int(policy["max_consecutive_target_failures"])
        model_limit = int(policy["max_consecutive_model_failures"])
        quarantine_reasons: list[str] = []
        if target_failures >= target_limit:
            quarantine_reasons.append("TARGET_FAILURE_RETRY_BUDGET")
        if model_failures >= model_limit:
            quarantine_reasons.append("MODEL_FAILURE_RETRY_BUDGET")
        if policy.get("kill_switch") is True:
            quarantine_reasons.insert(0, "GLOBAL_KILL_SWITCH")

        candidate, reason = gain_admitted(report or {})
        promoted_in_this_run = False
        if candidate and not quarantine_reasons:
            promoted_in_this_run = True
            promoted.append(aid)
        if quarantine_reasons:
            quarantined.append(aid)

        parent = before.get("receipt_sha256")
        receipt = {
            "schema": "janus.demiurge.scout_evolution_lifecycle.v1",
            "run_id": str(run_id),
            "agent_id": aid,
            "updated_at_utc": utc_now(),
            "turn": int(before.get("turn") or 0) + 1,
            "parent_receipt_sha256": parent if isinstance(parent, str) else None,
            "report_sha256": sha(report) if report is not None else None,
            "consecutive_target_failures": target_failures,
            "consecutive_model_failures": model_failures,
            "quarantine": bool(quarantine_reasons),
            "quarantine_reasons": quarantine_reasons,
            "promotion_candidate": candidate,
            "promotion_reason": reason,
            "promoted_in_this_run": promoted_in_this_run,
            "lesson_retained": bool(report is not None),
            "lineage_retained": True,
            "authority_delta": 0,
            "automatic_mutation": False,
            "automatic_merge": False,
            "world_truth": False,
        }
        receipt["receipt_sha256"] = sha(receipt)
        decisions[aid] = receipt

    result = {
        "schema": "janus.demiurge.scout_evolution_gate.v1",
        "run_id": str(run_id),
        "created_at_utc": utc_now(),
        "global_kill_switch": policy.get("kill_switch") is True,
        "agents_expected": len(expected),
        "agents_evaluated": len(decisions),
        "promoted": promoted,
        "quarantined": quarantined,
        "promotion_authority": "HUMAN_APPROVAL_REQUIRED",
        "automatic_promotion": False,
        "automatic_mutation": False,
        "automatic_merge": False,
        "decisions": decisions,
    }
    result["receipt_sha256"] = sha(result)
    return result


def persist(run_id: str, result: Dict[str, Any]) -> None:
    run_dir = OUTBOX / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    gate_path = run_dir / "SCOUT_EVOLUTION_GATE.json"
    gate_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LIFECYCLE.mkdir(parents=True, exist_ok=True)
    for aid, receipt in result["decisions"].items():
        (LIFECYCLE / f"{aid}.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        policy = default_policy()
        synthetic = {
            "SCOUT_A": {"status": "OBSERVED_REPOSITORY_STATE", "repository_snapshot": {"target_commit": "a"}, "analysis": {"summary": "ok", "observations": []}},
        }
        assert gain_admitted({"evolution_metrics": {"independent_external_holdout": True, "authority_delta": 0, "measured_gain": 0.1, "lineage_retained": True}})[0]
        assert not gain_admitted({})[0]
        assert model_ok(synthetic["SCOUT_A"])
        print("JANUS_SCOUT_EVOLUTION_GATE_SELF_TEST=PASS")
        return 0
    policy = load_policy()
    reports = load_reports(args.run_id)
    result = evaluate(args.run_id, reports, policy)
    persist(args.run_id, result)
    print(json.dumps({
        "status": "EVOLUTION_GATE_READY",
        "promoted": result["promoted"],
        "quarantined": result["quarantined"],
        "receipt_sha256": result["receipt_sha256"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
