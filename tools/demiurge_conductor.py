#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import time
import tempfile
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from tools.demiurge_full_launcher import (
    build_dispatch_command,
    discover_local,
    gh_workflow_inventory,
    normalize_active,
)

POLICY_SCHEMA = "janus.demiurge.conductor_policy.v1"
RECEIPT_SCHEMA = "janus.demiurge.conductor_receipt.v1"
STATE_SCHEMA = "janus.demiurge.conductor_state.v1"
TERMINAL = {"completed"}


def load_json(path: pathlib.Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise RuntimeError(f"JSON_OBJECT_REQUIRED:{path}")
    return obj


def canonical_sha(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def inspect_scout_protocol_replay(summary: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate replay accounting for later integration; never admit work."""
    agents = manifest.get("agents")
    if not isinstance(agents, list) or not all(isinstance(a, dict) and isinstance(a.get("id"), str) for a in agents):
        raise ValueError("SCOUT_REPLAY_MANIFEST_INVALID")
    expected = [a["id"] for a in agents]
    if len(expected) != 17 or len(set(expected)) != 17:
        raise ValueError("SCOUT_REPLAY_MANIFEST_INVALID")
    ids, missing = summary.get("agent_ids"), summary.get("agents_missing")
    if (summary.get("schema") != "janus.demiurge.scout_protocol_replay.v1"
            or summary.get("status") != "HOLD_UPSTREAM_ADAPTER"
            or summary.get("forecast_utility") != "HOLD_NO_REAL_OUTCOMES"
            or summary.get("scientific_authority") is not False
            or type(summary.get("agents_expected")) is not int
            or summary["agents_expected"] != len(expected)
            or not isinstance(ids, list) or not all(isinstance(x, str) for x in ids)
            or len(ids) != len(set(ids)) or not set(ids).issubset(expected)
            or type(summary.get("agents_received")) is not int
            or summary["agents_received"] != len(ids)
            or missing != [x for x in expected if x not in ids]):
        raise ValueError("SCOUT_REPLAY_SUMMARY_INVALID")
    return {"status": "HOLD_UPSTREAM_ADAPTER", "forecast_utility": "HOLD_NO_REAL_OUTCOMES",
            "agents_received": len(ids), "agents_expected": len(expected),
            "replay_is_evidence": False, "dispatch_authority": False}


def validate_policy(policy: dict[str, Any]) -> None:
    if policy.get("schema") != POLICY_SCHEMA or policy.get("enabled") is not True:
        raise RuntimeError("CONDUCTOR_POLICY_DISABLED_OR_UNSUPPORTED")
    auth = policy.get("authority") or {}
    forbidden = (
        "conductor_is_admission",
        "conductor_grants_code_admission",
        "conductor_grants_lifecycle",
        "conductor_grants_evidence_status",
        "conductor_bypasses_nexus",
        "conductor_bypasses_auditor",
        "child_success_is_world_truth",
    )
    if any(auth.get(k) is not False for k in forbidden) or auth.get("authority_delta") != 0:
        raise RuntimeError("CONDUCTOR_AUTHORITY_FIREWALL_FAIL")
    startup = policy.get("startup_sequence")
    pins = policy.get("workflow_blob_pins")
    if startup is not None or pins is not None:
        if not isinstance(startup, list) or not startup or len(startup) != len(set(startup)) or not isinstance(pins, dict) or set(startup) != set(pins) or not all(re.fullmatch(r"[A-Za-z0-9_.-]+\.yml", x) and re.fullmatch(r"[0-9a-f]{40}", pins[x]) for x in startup):
            raise RuntimeError("CONDUCTOR_STARTUP_POLICY_INVALID")
        if len(startup) >= int(policy.get("max_steps_per_cycle", 0)):
            raise RuntimeError("CONDUCTOR_STARTUP_BUDGET_INVALID")
    graph = policy.get("phase_graph")
    if not isinstance(graph, dict) or "START" not in graph:
        raise RuntimeError("CONDUCTOR_PHASE_GRAPH_REQUIRED")
    if int(policy.get("max_steps_per_cycle", 0)) not in range(1, 17):
        raise RuntimeError("CONDUCTOR_STEP_BUDGET_REJECTED")


def classify_phase(filename: str, policy: dict[str, Any]) -> str:
    override = (policy.get("phase_overrides") or {}).get(filename)
    if override:
        return str(override)
    for row in policy.get("phase_rules") or []:
        if not isinstance(row, dict):
            continue
        pattern = str(row.get("pattern") or "")
        phase = str(row.get("phase") or "")
        if pattern and phase and re.search(pattern, filename, flags=re.I):
            return phase
    return "VERIFY"


def admitted_buttons(
    policy: dict[str, Any],
    launcher_policy: dict[str, Any],
    workflow_dir: pathlib.Path,
    active_rows: list[dict[str, Any]],
    current_phase: str,
    used: set[str],
    step_count: int,
) -> list[dict[str, Any]]:
    excluded = set(str(x) for x in policy.get("excluded_workflows") or [])
    allowed_phases = set(str(x) for x in (policy.get("phase_graph") or {}).get(current_phase, []))
    active = normalize_active(active_rows)
    rows: list[dict[str, Any]] = []
    repeat = policy.get("repeat_workflow_in_same_cycle") is True
    for row in discover_local(workflow_dir, str(policy.get("self_workflow") or "janus-demiurge-conductor.yml")):
        filename = row["file"]
        pins = policy.get("workflow_blob_pins")
        if pins is not None:
            raw = (workflow_dir / filename).read_bytes()
            blob = hashlib.sha1(("blob %d" % len(raw)).encode() + b"\0" + raw).hexdigest()
            if pins.get(filename) != blob:
                continue
        if filename in excluded or row.get("is_self"):
            continue
        if row.get("manual_dispatch") is not True:
            continue
        remote = active.get(filename)
        if not remote or remote.get("state") != "active":
            continue
        if not repeat and filename in used:
            continue
        phase = classify_phase(filename, policy)
        if phase not in allowed_phases:
            continue
        rows.append({
            "kind": "WORKFLOW",
            "workflow": filename,
            "name": row.get("name") or filename,
            "phase": phase,
            "score_text": f"{phase} {row.get('name') or filename}",
            "declares_target_sha": row.get("declares_target_sha") is True,
            "delegates": row.get("delegates") or [],
        })
    minimum = int(policy.get("min_steps_before_complete", 2))
    if "COMPLETE" in allowed_phases and step_count >= minimum:
        rows.append({
            "kind": "COMPLETE",
            "workflow": None,
            "name": "COMPLETE CYCLE",
            "phase": "COMPLETE",
            "score_text": str((policy.get("native_choice") or {}).get("complete_score_text") or "COMPLETE CYCLE"),
            "declares_target_sha": False,
            "delegates": [],
        })
    return rows


def immunity_signal(row: dict[str, Any]) -> dict[str, Any]:
    """Bounded advisory telemetry only; absent evidence cannot establish protection."""
    try:
        from tools.beacon_external_receiver import check
        check(row)
        receipt = row.get("eternal_immunity_r1")
        if not isinstance(receipt, dict):
            return {"immunity_status": "HOLD_NO_RECEIPT"}
        check(receipt)
        custody = row["oei_r14b"]
        heredity = row["oei_r12"]
        check(custody)
        check(heredity)
        if not (row["schema"] == "janus.rubicon.organic_failure.r13c.v1"
                and receipt["schema"] == "janus.oei.eternal_immunity.r1.v1"
                and receipt["run_id"] == row["run_id"] == custody["run_id"] == heredity["run_id"]
                and receipt["manifest_sha"] == row["manifest_sha"] == custody["manifest_sha"] == heredity["manifest_sha"]
                and receipt["custody_sha256"] == custody["sha256"]
                and receipt["heredity_sha256"] == heredity["sha256"]
                and receipt["authority_delta"] == 0 and receipt["gs_delta"] == 0
                and row["production_authority"] is False
                and all(receipt[k] is False for k in ("training_admission", "repair_authorized",
                                                     "dispatch_authorized", "prevention_proven"))):
            raise ValueError("IMMUNITY_SCOPE")
        refs = receipt["candidate_references"]
        expected = {x["id"]: x["sha256"] for x in custody["candidates"]}
        if (not isinstance(refs, list) or not 0 <= len(refs) <= 64
                or type(receipt["candidate_count"]) is not int
                or receipt["candidate_count"] != len(refs) or len(expected) != len(refs)
                or len({x["id"] for x in refs}) != len(refs)
                or any(expected.get(x["id"]) != x["evidence_sha256"]
                       or x["transfer_attested"] is not False
                       or x["recipient_reverification"] != "REQUIRED" for x in refs)
                or receipt["recipient_ack_count"] != 0
                or receipt["verified_agent_protection_fraction"] is not None
                or receipt["damage_reproduction"] is not None):
            raise ValueError("IMMUNITY_EVIDENCE")
        return {"immunity_status": "HOLD_RECIPIENT_REVERIFICATION",
                "immunity_candidate_count": len(refs), "immunity_receipt_sha256": receipt["sha256"],
                "immunity_recipient_ack_count": 0, "immunity_prevention_proven": False}
    except (ValueError, TypeError, KeyError, AttributeError, ImportError):
        return {"immunity_status": "HOLD_UNVERIFIED_RECEIPT"}


def bounded_signal(path: str) -> dict[str, Any]:
    raw: bytes | None = None
    # The existing Conductor must consume this run's actual engineering result, not yesterday's committed signal.
    if path in ("demiurge/conductor/state/RUBICON_LIVE_REGISTRY_R13A.json","demiurge/conductor/state/RUBICON_ORGANIC_FAILURE_R13C.json"):
        local=pathlib.Path(path)
        if os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ID") and local.is_file():
            try:
                from tools.beacon_external_receiver import check
                candidate=local.read_bytes()
                row=json.loads(candidate);check(row)
                if row.get("schema")==("janus.rubicon.organic_failure.r13c.v1" if path.endswith("RUBICON_ORGANIC_FAILURE_R13C.json") else "janus.rubicon.live_registry.r13a.v1") and row.get("run_id")==os.environ["GITHUB_RUN_ID"] and row.get("production_authority") is False and row.get("provider_calls")==0:
                    return {"path":path,"sha256":hashlib.sha256(candidate).hexdigest(),"summary":{k:row[k] for k in ("status","record_count","gap_count","reconstructed_links","selected_count","new_failure_count","observed_repositories","training_eligible_count") if k in row} | (immunity_signal(row) if path.endswith("RUBICON_ORGANIC_FAILURE_R13C.json") else {}),"source":"CURRENT_CYCLE_VERIFIED_LOCAL"}
            except (OSError,ValueError,TypeError,KeyError):
                pass
    p = subprocess.run(["git", "show", f"origin/main:{path}"], capture_output=True)
    if p.returncode == 0:
        raw = p.stdout
    else:
        local = pathlib.Path(path)
        if local.is_file():
            raw = local.read_bytes()
    if raw is None:
        return {"path": path, "state": "MISSING"}
    try:
        obj = json.loads(raw.decode("utf-8"))
    except Exception:
        return {"path": path, "state": "UNPARSEABLE", "sha256": hashlib.sha256(raw).hexdigest()}
    if not isinstance(obj, dict):
        return {"path": path, "state": "NON_OBJECT", "sha256": hashlib.sha256(raw).hexdigest()}
    keys = (
        "schema", "status", "state", "selected_candidate_id", "record_count",
        "training_eligible_count", "last_training_status", "source_attempt_count",
        "promotion_count", "rejection_count",
    )
    return {
        "path": path,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "summary": {k: obj[k] for k in keys if k in obj and isinstance(obj[k], (str, int, float, bool, type(None)))} | (immunity_signal(obj) if path.endswith("RUBICON_ORGANIC_FAILURE_R13C.json") else {}),
    }


def refresh_signals(policy: dict[str, Any]) -> list[dict[str, Any]]:
    subprocess.run(["git", "fetch", "origin", "main"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return [bounded_signal(str(path)) for path in policy.get("state_inputs") or []]


def decision_prompt(
    *, source_sha: str, current_phase: str, step_count: int,
    history: list[dict[str, Any]], signals: list[dict[str, Any]], candidates: list[dict[str, Any]],
) -> str:
    hist = [
        {
            "workflow": h.get("workflow"), "phase": h.get("phase"),
            "conclusion": h.get("conclusion"), "status": h.get("status"),
        }
        for h in history[-6:]
    ]
    payload = {
        "source": source_sha[:12],
        "phase": current_phase,
        "step": step_count,
        "history": hist,
        "signals": signals,
        "choices": [{"phase": c["phase"], "button": c["workflow"] or "COMPLETE"} for c in candidates],
    }
    return "JANUS CONDUCTOR STATE|" + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "|NEXT="


def select_with_scorer(
    prompt: str,
    candidates: list[dict[str, Any]],
    score_fn: Callable[[str, str], float],
    *, current_phase: str, history: list[dict[str, Any]], policy: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not candidates:
        raise RuntimeError("CONDUCTOR_NO_ADMITTED_BUTTONS")
    cfg = policy.get("native_choice") or {}
    fail_penalty = float(cfg.get("failure_penalty_nll", 0.06))
    same_phase_penalty = float(cfg.get("repeat_phase_penalty_nll", 0.02))
    last_failures = {h.get("workflow") for h in history[-4:] if h.get("conclusion") not in (None, "success")}
    scored: list[dict[str, Any]] = []
    for row in candidates:
        raw = float(score_fn(prompt, row["score_text"]))
        penalty = 0.0
        if row.get("workflow") in last_failures:
            penalty += fail_penalty
        if row.get("phase") == current_phase and row.get("phase") != "COMPLETE":
            penalty += same_phase_penalty
        scored.append(dict(row, raw_nll=raw, policy_penalty_nll=penalty, adjusted_nll=raw + penalty))
    scored.sort(key=lambda x: (x["adjusted_nll"], x.get("workflow") or ""))
    return scored[0], scored


def native_select(
    checkpoint: pathlib.Path, prompt: str, candidates: list[dict[str, Any]],
    *, current_phase: str, history: list[dict[str, Any]], policy: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not checkpoint.is_file():
        raise RuntimeError("CONDUCTOR_PROMOTED_CHECKPOINT_REQUIRED")
    from janus_model.train_registry import load_checkpoint
    from janus_model.decision import continuation_avg_nll
    model, _ = load_checkpoint(checkpoint)
    return select_with_scorer(
        prompt, candidates, lambda p, c: continuation_avg_nll(model, p, c),
        current_phase=current_phase, history=history, policy=policy,
    )


def replace_input(cmd: list[str], key: str, value: str) -> list[str]:
    needle = key + "="
    out = list(cmd)
    for i, token in enumerate(out):
        if token == "-f" and i + 1 < len(out) and out[i + 1].startswith(needle):
            out[i + 1] = needle + value
            return out
    out.extend(["-f", needle + value])
    return out


def list_workflow_run_ids(repo: str, workflow: str) -> set[int]:
    p = subprocess.run(
        ["gh", "run", "list", "--repo", repo, "--workflow", workflow, "--event", "workflow_dispatch", "--limit", "30", "--json", "databaseId"],
        text=True, capture_output=True,
    )
    if p.returncode != 0:
        return set()
    try:
        rows = json.loads(p.stdout or "[]")
        return {int(r["databaseId"]) for r in rows if isinstance(r, dict) and r.get("databaseId")}
    except Exception:
        return set()


def observe_new_run(repo: str, workflow: str, before: set[int], timeout: int = 90) -> int | None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        current = list_workflow_run_ids(repo, workflow)
        new = sorted(current - before, reverse=True)
        if new:
            return new[0]
        time.sleep(3)
    return None


def wait_run(repo: str, run_id: int, timeout: int, poll: int) -> dict[str, Any]:
    deadline = time.time() + timeout
    last: dict[str, Any] = {}
    while time.time() < deadline:
        p = subprocess.run(
            ["gh", "run", "view", str(run_id), "--repo", repo, "--json", "status,conclusion,url,headSha,workflowName"],
            text=True, capture_output=True,
        )
        if p.returncode == 0:
            try:
                last = json.loads(p.stdout or "{}")
            except Exception:
                last = {}
            if last.get("status") in TERMINAL:
                return dict(last, terminal=True)
        time.sleep(poll)
    return dict(last, terminal=False, timeout=True)


def exact_dispatch_id(repo: str, stdout: str) -> int | None:
    match = re.fullmatch(r"https://github\.com/" + re.escape(repo) + r"/actions/runs/([0-9]+)", stdout.strip())
    return int(match.group(1)) if match else None


def follow_research_handoff(repo, source_sha, sense, policy):
    """Observe only the native run explicitly named by this exact SENSE run."""
    hold = {"workflow": "janus-native-model.yml", "phase": "THINK",
            "status": "CAUSAL_HANDOFF_HOLD", "conclusion": "unknown", "terminal": False}
    def require(ok, reason):
        if not ok:
            raise ValueError(reason)
    def gh_json(endpoint):
        return json.loads(subprocess.check_output(["gh","api",endpoint], text=True, timeout=40))
    def git(*args):
        return subprocess.check_output(["git",*args], text=True, timeout=90).strip()
    def download(rid, name, dest, limit):
        rows = gh_json(f"repos/{repo}/actions/runs/{rid}/artifacts?per_page=100")
        require(rows["total_count"] <= 100, "ARTIFACT_INVENTORY_INCOMPLETE")
        matches = [a for a in rows["artifacts"] if a["name"] == name]
        require(len(matches)==1 and matches[0]["expired"] is False and
                0 < matches[0]["size_in_bytes"] <= limit, "ARTIFACT_UNAVAILABLE")
        subprocess.run(["gh","run","download",str(rid),"--repo",repo,"--name",name,
                        "--dir",str(dest)],check=True,timeout=120,capture_output=True)
    def read_one(dest, filename):
        paths = list(dest.rglob(filename))
        require(len(paths)==1 and paths[0].is_file() and paths[0].stat().st_size<=1000000,
                "RECEIPT_FILE_INVALID:"+filename)
        return json.loads(paths[0].read_text())
    try:
        sid=sense["run_id"]
        dispatch_sha=sense.get("dispatch_source_sha",source_sha)
        require(sense.get("conclusion")=="success" and sense.get("child_head_sha")==dispatch_sha
                and sense.get("dispatch_returncode")==0 and exact_dispatch_id(repo,sense.get("dispatch_stdout",""))==sid,
                "SENSE_NOT_EXACT_DISPATCH")
        sr=gh_json(f"repos/{repo}/actions/runs/{sid}")
        require(sr["id"]==sid and sr["head_sha"]==dispatch_sha and sr["head_branch"]=="main"
                and sr["path"]==".github/workflows/janus-research-spine.yml"
                and sr["event"]=="workflow_dispatch" and sr["conclusion"]=="success"
                and sr["head_repository"]["full_name"]==repo,"SENSE_METADATA_MISMATCH")
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp)
            download(sid,f"research-native-handoff-{sid}-{sr['run_attempt']}",root/"sense",1000000)
            h=read_one(root/"sense","NATIVE_HANDOFF.json")
            require(h["schema"]=="janus.research_spine.native_handoff.v1" and h["repository"]==repo
                    and h["sense_run_id"]==sid and h["sense_attempt"]==sr["run_attempt"]
                    and h["sense_source_sha"]==dispatch_sha and h["authority_delta"]==0,
                    "HANDOFF_IDENTITY_MISMATCH")
            persisted=h["persisted_sha"]; context=h["context_sha256"]; tid=h["think_run_id"]
            computation_base=h["sense_computation_base_sha"]
            require(re.fullmatch(r"[0-9a-f]{40}",persisted) and re.fullmatch(r"[0-9a-f]{64}",context)
                    and re.fullmatch(r"[0-9a-f]{40}",computation_base)
                    and type(tid) is int and tid>sid,"HANDOFF_FIELDS_INVALID")
            tr=gh_json(f"repos/{repo}/actions/runs/{tid}")
            # Dispatch metadata may lag the persisted SENSE context; it is
            # not the computation base. Keep exact run identity and prove
            # linear ancestry, reviewed code and actual context consumption.
            event_sha=tr["head_sha"]
            require(tr["id"]==tid and tr["head_branch"]=="main"
                    and tr["path"]==".github/workflows/janus-native-model.yml" and tr["event"]=="workflow_dispatch"
                    and tr["head_repository"]["full_name"]==repo and tr["run_attempt"]==1
                    and re.fullmatch(r"[0-9a-f]{40}",event_sha),"THINK_METADATA_MISMATCH")
            git("fetch","origin","main")
            git("merge-base","--is-ancestor",source_sha,dispatch_sha)
            git("merge-base","--is-ancestor",dispatch_sha,computation_base)
            git("merge-base","--is-ancestor",computation_base,persisted)
            require(git("rev-parse",computation_base+":.github/workflows/janus-research-spine.yml")==policy["workflow_blob_pins"]["janus-research-spine.yml"],"SENSE_WORKFLOW_PIN_CHANGED")
            git("merge-base","--is-ancestor",dispatch_sha,event_sha)
            git("merge-base","--is-ancestor",event_sha,persisted)
            pin=policy["workflow_blob_pins"]["janus-native-model.yml"]
            workflow_path=":.github/workflows/janus-native-model.yml"
            require(git("rev-parse",event_sha+workflow_path)==pin
                    and git("rev-parse",persisted+workflow_path)==pin,"THINK_WORKFLOW_PIN_CHANGED")
            path="janus_model/state/JANUS_RESEARCH_SPINE.json"
            require(json.loads(git("show",persisted+":"+path))["context_sha256"]==context,"PERSISTED_CONTEXT_MISMATCH")
            result=wait_run(repo,tid,int(policy.get("wait_timeout_seconds",900)),int(policy.get("poll_interval_seconds",10)))
            require(result.get("terminal") is True and result.get("conclusion")=="success"
                    and result.get("headSha")==event_sha,"THINK_NOT_SUCCESS")
            final=gh_json(f"repos/{repo}/actions/runs/{tid}")
            require(all(final.get(k)==tr.get(k) for k in
                        ("id","head_sha","head_branch","path","event","run_attempt"))
                    and final["head_repository"]["full_name"]==repo
                    and final.get("status")=="completed" and final.get("conclusion")=="success",
                    "THINK_FINAL_METADATA_MISMATCH")
            download(tid,f"janus-native-model-{tid}",root/"think",100000000)
            brain=read_one(root/"think","brain-base.json")
            brain_sha=brain["head_sha"]
            require(re.fullmatch(r"[0-9a-f]{40}",brain_sha),"THINK_BRAIN_SHA_INVALID")
            git("fetch","origin","main")
            git("merge-base","--is-ancestor",persisted,brain_sha)
            git("merge-base","--is-ancestor",brain_sha,"origin/main")
            require(git("rev-parse",brain_sha+workflow_path)==pin,"THINK_BRAIN_WORKFLOW_PIN_CHANGED")
            require(json.loads(git("show",brain_sha+":"+path))["context_sha256"]==context,"THINK_CONTEXT_SUPERSEDED")
            guard=read_one(root/"think","persist-guard.json")
            require(guard.get("status")=="FRESH_BRAIN_BASE" and guard.get("downstream_persisted") is True,
                    "THINK_PERSISTENCE_UNVERIFIED")
            inference=list((root/"think").rglob("native-inference.txt"))
            require(len(inference)==1 and inference[0].stat().st_size>0,"THINK_INFERENCE_MISSING")
            return dict(hold,status="CAUSAL_HANDOFF_VERIFIED",conclusion="success",terminal=True,
                        run_id=tid,sense_run_id=sid,child_head_sha=event_sha,brain_base_sha=brain_sha,
                        persisted_context_sha=persisted,think_event_sha=event_sha,think_attempt=tr["run_attempt"],
                        context_sha256=context,sense_computation_base_sha=computation_base,dispatch_origin="RESEARCH_SPINE",
                        child_url=result.get("url"),authority_delta=0)
    except (KeyError,TypeError,ValueError,OSError,subprocess.SubprocessError) as exc:
        return dict(hold,reason=str(exc)[:300])


def fresh_dispatch_source(source_sha: str, workflow: str, policy: dict[str, Any]) -> str:
    """Refresh state at a phase boundary; never silently adopt changed execution policy."""
    def git(*args):
        return subprocess.check_output(["git", *args], text=True, timeout=90).strip()
    git("fetch", "origin", "main")
    fresh = git("rev-parse", "origin/main")
    git("merge-base", "--is-ancestor", source_sha, fresh)
    for path in ("demiurge/JANUS_CONDUCTOR_POLICY.json",
                 "demiurge/DEMIURGE_LAUNCHER_POLICY.json",
                 "tools/demiurge_conductor.py", "tools/demiurge_full_launcher.py"):
        if git("rev-parse", source_sha + ":" + path) != git("rev-parse", fresh + ":" + path):
            raise ValueError("CYCLE_POLICY_OR_CODE_CHANGED:" + path)
    if git("rev-parse", fresh + ":.github/workflows/" + workflow) != policy["workflow_blob_pins"][workflow]:
        raise ValueError("CHILD_WORKFLOW_PIN_CHANGED:" + workflow)
    return fresh


def await_startup_slot(repo, workflow, source_sha, policy):
    """Bounded resource wait, never causal adoption of another run."""
    timeout = int(policy.get("wait_timeout_seconds", 900))
    poll = int(policy.get("poll_interval_seconds", 10))
    if not 1 <= timeout <= 900 or not 1 <= poll <= 60:
        return {"status":"ACTIVE_SLOT_POLICY_HOLD","observed_conflicts":[]}
    start = time.monotonic()
    deadline = start + timeout
    seen = {}
    def finish(status, **extra):
        return dict(status=status, observed_conflicts=list(seen.values()),
                    slot_wait_ms=int((time.monotonic()-start)*1000), **extra)
    while time.monotonic() < deadline:
        try:
            fresh = fresh_dispatch_source(source_sha, workflow, policy)
        except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
            return finish("PHASE_SOURCE_HOLD", reason=str(exc)[:300])
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            break
        try:
            q = subprocess.run(["gh","run","list","--repo",repo,"--workflow",workflow,
                "--branch","main","--limit","100","--json","databaseId,status,headSha"],
                text=True,capture_output=True,timeout=min(30,remaining))
            if q.returncode:
                return finish("ACTIVE_INVENTORY_HOLD")
            rows = json.loads(q.stdout)
            if not isinstance(rows,list):
                return finish("ACTIVE_INVENTORY_INCOMPLETE_HOLD")
            if len(rows)>=100:
                # A full recent-history page is not proof of an incomplete
                # ACTIVE inventory. Query each nonterminal status separately.
                # Verify every previously observed conflict by exact run ID.
                active_rows={}
                for status_filter in ("queued","in_progress","requested","waiting","pending"):
                    remaining=deadline-time.monotonic()
                    if remaining<=0:return finish("ACTIVE_SLOT_TIMEOUT_HOLD")
                    filtered=subprocess.run(["gh","run","list","--repo",repo,"--workflow",workflow,
                        "--branch","main","--status",status_filter,"--limit","100","--json","databaseId,status,headSha"],
                        text=True,capture_output=True,timeout=min(30,remaining))
                    if filtered.returncode:return finish("ACTIVE_INVENTORY_HOLD")
                    batch=json.loads(filtered.stdout)
                    if not isinstance(batch,list) or len(batch)>=100:return finish("ACTIVE_INVENTORY_INCOMPLETE_HOLD")
                    for row in batch:
                        rid=row["databaseId"]
                        if rid in active_rows and active_rows[rid]["headSha"]!=row["headSha"]:
                            return finish("ACTIVE_INVENTORY_IDENTITY_HOLD")
                        active_rows[rid]=row
                for rid in seen:
                    if rid in active_rows:continue
                    remaining=deadline-time.monotonic()
                    if remaining<=0:return finish("ACTIVE_SLOT_TIMEOUT_HOLD")
                    exact=subprocess.run(["gh","run","view",str(rid),"--repo",repo,
                        "--json","databaseId,status,headSha"],text=True,capture_output=True,timeout=min(30,remaining))
                    if exact.returncode:return finish("ACTIVE_SLOT_TERMINAL_UNVERIFIED_HOLD")
                    row=json.loads(exact.stdout)
                    if row["databaseId"]!=rid or row["headSha"]!=seen[rid]["head_sha"]:
                        return finish("ACTIVE_INVENTORY_IDENTITY_HOLD")
                    active_rows[rid]=row
                rows=list(active_rows.values())
            active = []
            ids = set()
            for row in rows:
                rid, status, head = row["databaseId"], row["status"], row["headSha"]
                if (type(rid) is not int or rid<=0 or rid in ids or
                    not isinstance(status,str) or not status or
                    not isinstance(head,str) or not re.fullmatch(r"[0-9a-f]{40}",head)):
                    return finish("ACTIVE_INVENTORY_INVALID_HOLD")
                ids.add(rid)
                if rid in seen and seen[rid]["head_sha"] != head:
                    return finish("ACTIVE_INVENTORY_IDENTITY_HOLD")
                if status=="completed":
                    if rid in seen:seen[rid]["terminal_seen"]=True
                    continue
                active.append(rid)
                if rid not in seen:
                    seen[rid]={"run_id":rid,"head_sha":head,
                               "relation":"SAME_SOURCE" if head==fresh else "OTHER_SOURCE",
                               "terminal_seen":False,"adopted_as_child":False}
            if len(seen)>4:
                return finish("ACTIVE_SLOT_CONFLICT_BUDGET_HOLD")
            if not active:
                # A disappeared run is not proven terminal; do not adopt it.
                if any(not x["terminal_seen"] for x in seen.values()):
                    return finish("ACTIVE_SLOT_TERMINAL_UNVERIFIED_HOLD")
                if time.monotonic()>=deadline:break
                checked=fresh_dispatch_source(source_sha,workflow,policy)
                if checked!=fresh:continue
                if time.monotonic()>=deadline:break
                return finish("SLOT_READY",phase_source_sha=checked)
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
            return finish("ACTIVE_INVENTORY_HOLD",reason=str(exc)[:300])
        time.sleep(min(poll,max(0.,deadline-time.monotonic())))
    return finish("ACTIVE_SLOT_TIMEOUT_HOLD")


def dispatch_and_wait(
    *, chosen: dict[str, Any], repo: str, source_sha: str,
    launcher_policy: dict[str, Any], policy: dict[str, Any], prompt: str,
) -> dict[str, Any]:
    workflow = str(chosen["workflow"])
    slot = None
    if policy.get("startup_sequence"):
        slot=await_startup_slot(repo,workflow,source_sha,policy)
        if slot["status"]!="SLOT_READY":
            return {"workflow":workflow,"phase":chosen["phase"],"status":slot["status"],
                    "active_slot":slot,"conclusion":"unknown","terminal":False}
        phase_source_sha=slot["phase_source_sha"]
    else:
        phase_source_sha=source_sha
    before = set() if slot is not None else list_workflow_run_ids(repo, workflow)
    row = {
        "file": workflow,
        "declares_target_sha": chosen.get("declares_target_sha") is True,
    }
    cmd = build_dispatch_command(
        row, repo, str(policy.get("dispatch_ref") or "main"), phase_source_sha, launcher_policy,
    )
    if workflow == "janus-native-model.yml":
        cmd = replace_input(cmd, "mode", "run")
        cmd = replace_input(cmd, "prompt", "JANUS Conductor: choose and execute the next bounded system action; cycle state digest=" + hashlib.sha256(prompt.encode()).hexdigest()[:16])
    started = datetime.now(timezone.utc).isoformat()
    p = subprocess.run(cmd, text=True, capture_output=True)
    base = {
        "workflow": workflow,
        "phase": chosen["phase"],
        "dispatch_started_at": started,
        "active_slot": slot,
        "dispatch_source_sha": phase_source_sha,
        "dispatch_command": cmd,
        "dispatch_returncode": p.returncode,
        "dispatch_stdout": p.stdout.strip()[-1000:],
        "dispatch_stderr": p.stderr.strip()[-1000:],
    }
    if p.returncode != 0:
        return dict(base, status="DISPATCH_FAILED", conclusion="dispatch_failed", terminal=True)
    run_id = exact_dispatch_id(repo, p.stdout) if policy.get('startup_sequence') else observe_new_run(repo, workflow, before)
    if run_id is None:
        return dict(base, status="DISPATCHED_UNOBSERVED", conclusion="unknown", terminal=False)
    result = wait_run(
        repo, run_id,
        int(policy.get("wait_timeout_seconds", 900)),
        int(policy.get("poll_interval_seconds", 10)),
    )
    if policy.get("startup_sequence") and result.get("headSha") != phase_source_sha:
        return dict(base, status="DISPATCH_SOURCE_DRIFT_HOLD", run_id=run_id, child_head_sha=result.get("headSha"), conclusion="unknown", terminal=False)
    return dict(
        base,
        status="CHILD_TERMINAL" if result.get("terminal") else "CHILD_TIMEOUT",
        run_id=run_id,
        conclusion=result.get("conclusion") or ("timeout" if result.get("timeout") else "unknown"),
        child_status=result.get("status"),
        child_head_sha=result.get("headSha"),
        child_url=result.get("url"),
        terminal=result.get("terminal") is True,
    )


def module_event(event, cycle_id, workflow, phase, **fields):
    """Emit bounded lifecycle metadata; never expose command, prompt or token."""
    try:
        if os.environ.get("GITHUB_REPOSITORY") != "Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF") != "refs/heads/main":
            return
        row = {"schema": "janus.conductor.module_lifecycle.r35.v1",
               "event": event, "cycle_id": cycle_id, "workflow": workflow, "phase": phase,
               "conductor_run_id": os.environ.get("GITHUB_RUN_ID"),
               "conductor_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
               "observed_utc": datetime.now(timezone.utc).isoformat(),
               "authority_delta": 0, **fields}
        print("CONDUCTOR_MODULE_EVENT=" + json.dumps(row, sort_keys=True), flush=True)
    except (OSError, ValueError, TypeError):
        pass


def load_cycle_predecessor(source_sha: str, state_path: pathlib.Path, out_dir: pathlib.Path,
                           *, expected_cycle: str = "", expected_digest: str = "",
                           expected_run: str = "", expected_state: str = "") -> dict[str, Any] | None:
    """Read exact committed state, never a mutable cache or uncommitted file."""
    def read_at(path):
        p = subprocess.run(["git", "show", f"{source_sha}:{path.as_posix()}"],
                           capture_output=True, check=True, timeout=30)
        return json.loads(p.stdout)
    expected = (expected_cycle, expected_digest, expected_run, expected_state)
    if any(expected) and not all(expected):
        raise ValueError("CONDUCTOR_RELAY_PARTIAL_PARENT")
    try:
        state = read_at(state_path)
    except subprocess.CalledProcessError:
        if any(expected) or os.environ.get("GITHUB_REF") == "refs/heads/main":
            raise ValueError("CONDUCTOR_RELAY_PARENT_STATE_MISSING")
        return None
    cycle = state["last_cycle_id"]
    if not re.fullmatch(r"demiurge-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}", cycle):
        raise ValueError("CONDUCTOR_PARENT_CYCLE_INVALID")
    prior = read_at(out_dir / (cycle + ".json"))
    digest = canonical_sha(prior)
    if (state.get("schema") != STATE_SCHEMA or prior.get("schema") != RECEIPT_SCHEMA
            or state.get("last_receipt_sha256") != digest or prior.get("cycle_id") != cycle
            or state.get("authority_delta") != 0 or prior.get("authority_delta") != 0
            or prior.get("repository") != "Hawkar-usls/Janus-Demiurge"
            or state.get("last_source_sha") != prior.get("source_sha")
            or state.get("last_final_phase") != prior.get("final_phase")
            or state.get("last_terminal_reason") != prior.get("terminal_reason")):
        raise ValueError("CONDUCTOR_PARENT_BINDING_INVALID")
    lineage = prior.get("lineage") or {}
    depth = 0
    if all(expected):
        if (cycle != expected_cycle or digest != expected_digest
                or canonical_sha(state) != expected_state
                or lineage.get("run_id") != expected_run or lineage.get("run_attempt") != "1"
                or expected_run == os.environ.get("GITHUB_RUN_ID")
                or prior.get("final_phase") != "COMPLETE"
                or prior.get("terminal_reason") != "JANUS_SELECTED_COMPLETE"
                or type(lineage.get("depth")) is not int or lineage["depth"] not in (0, 1)):
            raise ValueError("CONDUCTOR_RELAY_EXACT_PARENT_REQUIRED")
        depth = lineage["depth"] + 1
    return {"cycle_id": cycle, "receipt_sha256": digest, "state_sha256": canonical_sha(state),
            "source_sha": source_sha, "run_id": lineage.get("run_id"),
            "final_phase": prior["final_phase"], "terminal_reason": prior["terminal_reason"],
            "dispatch_count": prior["dispatch_count"], "depth": depth,
            "relay_verified": bool(all(expected)), "child_conclusions": state.get("last_child_conclusions", [])}


def run_cycle(
    *, policy: dict[str, Any], launcher_policy: dict[str, Any], repo: str,
    source_sha: str, workflow_dir: pathlib.Path, active_rows: list[dict[str, Any]],
    checkpoint: pathlib.Path, predecessor: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    validate_policy(policy)
    cycle_id = f"demiurge-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{source_sha[:8]}"
    current_phase = "START"
    used: set[str] = set()
    history: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    max_steps = int(policy["max_steps_per_cycle"])
    terminal_reason = "STEP_BUDGET_EXHAUSTED"

    # Stars/JanusConductor boot order is the local admitted startup policy.
    # A planned module is never evidence that the workflow ran.
    boot_order = list(policy.get("startup_sequence") or [])
    for rank, name in enumerate(boot_order):
        module_event("MODULE_PLANNED", cycle_id, name, "START", priority=rank)

    for step in range(max_steps):
        signals = refresh_signals(policy)
        if predecessor is not None:
            signals.insert(0, {"path": "CONDUCTOR_VERIFIED_PREDECESSOR",
                            "sha256": predecessor["receipt_sha256"],
                            "summary": predecessor})
        candidates = admitted_buttons(
            policy, launcher_policy, workflow_dir, active_rows,
            current_phase, used, step,
        )
        startup = policy.get("startup_sequence") or []
        if step < len(startup):
            candidates = [c for c in candidates if c.get("workflow") == startup[step]]
        if not candidates:
            terminal_reason = "NO_ADMITTED_BUTTONS"
            break
        prompt = decision_prompt(
            source_sha=source_sha, current_phase=current_phase,
            step_count=step, history=history, signals=signals, candidates=candidates,
        )
        chosen, scores = native_select(
            checkpoint, prompt, candidates,
            current_phase=current_phase, history=history, policy=policy,
        )
        decision = {
            "step": step + 1,
            "current_phase": current_phase,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "signals": signals,
            "candidate_count": len(candidates),
            "scores": [
                {
                    "workflow": x.get("workflow"), "phase": x["phase"],
                    "raw_nll": x["raw_nll"], "policy_penalty_nll": x["policy_penalty_nll"],
                    "adjusted_nll": x["adjusted_nll"],
                }
                for x in scores
            ],
            "chosen": {"kind": chosen["kind"], "workflow": chosen.get("workflow"), "phase": chosen["phase"]},
        }
        decisions.append(decision)
        if chosen["kind"] == "COMPLETE":
            terminal_reason = "JANUS_SELECTED_COMPLETE"
            current_phase = "COMPLETE"
            break
        module_event("PHASE_SELECTED", cycle_id, chosen["workflow"], chosen["phase"])
        started_ns = time.monotonic_ns()
        if startup and chosen["workflow"] == "janus-native-model.yml" and history and history[-1].get("workflow") == "janus-research-spine.yml":
            result = follow_research_handoff(repo, source_sha, history[-1], policy)
        else:
            result = dispatch_and_wait(
                chosen=chosen, repo=repo, source_sha=source_sha,
                launcher_policy=launcher_policy, policy=policy, prompt=prompt,
            )
        result = dict(result, observation_ms=(time.monotonic_ns()-started_ns)//1_000_000)
        module_event("PHASE_OBSERVED_RESULT", cycle_id, chosen["workflow"], chosen["phase"],
                     child_run_id=result.get("run_id"), status=result.get("status"), observation_ms=result["observation_ms"],
                     conclusion=result.get("conclusion"), terminal=result.get("terminal") is True)
        history.append(result)
        used.add(str(chosen["workflow"]))
        current_phase = chosen["phase"]
        if result.get("terminal") is not True:
            terminal_reason = "CHILD_RESULT_UNRESOLVED__STOP_FAIL_CLOSED"
            break
        if startup and result.get("conclusion") != "success":
            terminal_reason = "STARTUP_CHILD_NON_SUCCESS__STOP_FAIL_CLOSED"
            break
    else:
        terminal_reason = "STEP_BUDGET_EXHAUSTED"

    authority = policy["authority"]
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "cycle_id": cycle_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repository": repo,
        "source_sha": source_sha,
        "native_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "policy_sha256": canonical_sha(policy),
        "launcher_policy_sha256": canonical_sha(launcher_policy),
        "decision_count": len(decisions),
        "dispatch_count": len(history),
        "final_phase": current_phase,
        "terminal_reason": terminal_reason,
        "decisions": decisions,
        "child_runs": history,
        "authority": authority,
        "authority_delta": 0,
        "claim_ceiling": {
            "native_choice_is_admission": False,
            "dispatch_is_success": False,
            "child_success_is_world_truth": False,
            "conductor_bypasses_child_gates": False,
        },
        "law": policy.get("law"),
    }
    state = {
        "schema": STATE_SCHEMA,
        "status": "CONDUCTOR_CYCLE_RECORDED",
        "last_cycle_id": cycle_id,
        "last_source_sha": source_sha,
        "last_receipt_sha256": canonical_sha(receipt),
        "last_final_phase": current_phase,
        "last_terminal_reason": terminal_reason,
        "last_dispatch_count": len(history),
        "module_boot_order": boot_order,
        "module_events": [
            {key: h.get(key) for key in ("workflow", "phase", "run_id", "status",
                                        "conclusion", "terminal", "observation_ms")}
            for h in history
        ],
        "last_child_conclusions": [
            {"workflow": h.get("workflow"), "phase": h.get("phase"), "conclusion": h.get("conclusion")}
            for h in history
        ],
        "authority_delta": 0,
    }
    rc = 0 if terminal_reason in {"JANUS_SELECTED_COMPLETE", "STEP_BUDGET_EXHAUSTED"} else 2
    return receipt, state, rc


def key_observer_inventory(repo: str, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Recover exactly the already admitted KEY observer, not every missing workflow."""
    filename = "key-r21-periodic-observer.yml"
    before = normalize_active(rows)
    if filename in before:
        return rows, {"bulk_count": len(rows), "key_in_bulk": True, "targeted_lookup": False,
                      "state": before[filename]["state"]}
    p = subprocess.run(["gh", "api", f"repos/{repo}/actions/workflows/{filename}"],
                       capture_output=True, text=True, timeout=30)
    if p.returncode != 0:
        return rows, {"bulk_count": len(rows), "key_in_bulk": False, "targeted_lookup": True, "state": "UNKNOWN"}
    try:
        obj = json.loads(p.stdout)
    except ValueError:
        return rows, {"bulk_count": len(rows), "key_in_bulk": False, "targeted_lookup": True, "state": "INVALID"}
    if not isinstance(obj, dict) or obj.get("path") != ".github/workflows/" + filename or obj.get("state") != "active":
        return rows, {"bulk_count": len(rows), "key_in_bulk": False, "targeted_lookup": True, "state": "NOT_ACTIVE_OR_INVALID"}
    return rows + [{"path": obj["path"], "name": str(obj.get("name") or filename), "state": "active"}], {
        "bulk_count": len(rows), "key_in_bulk": False, "targeted_lookup": True, "state": "active"}


def startup_workflow_inventory(repo, rows, policy):
    """Resolve independent startup inventory reads in parallel, preserving ordered gates."""
    known = normalize_active(rows)
    filenames = policy.get("startup_sequence") or []
    def probe(filename):
        if filename in known:
            return {"workflow": filename, "state": known[filename]["state"], "source": "bulk"}, None
        try:
            p = subprocess.run(["gh", "api", f"repos/{repo}/actions/workflows/{filename}"],
                               capture_output=True, text=True, timeout=30)
            obj = json.loads(p.stdout) if p.returncode == 0 else {}
        except (ValueError, OSError, subprocess.SubprocessError):
            obj = {}
        valid = isinstance(obj, dict) and obj.get("path") == ".github/workflows/" + filename
        state = obj.get("state", "UNKNOWN") if valid else "UNKNOWN"
        row = {"path": obj["path"], "name": str(obj.get("name") or filename), "state": "active"} if state == "active" else None
        return {"workflow": filename, "state": state, "source": "targeted"}, row
    # COOLING TOWER: independent bounded reads. No parallel state mutation or dispatch.
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(probe, filenames))
    return rows + [row for _, row in results if row is not None], [obs for obs, _ in results]


# Blueprint is an existing Demi_Head reference module, pinned to its reviewed main.
BLUEPRINT_MAIN_SHA = "3f9d88a5212f87cd6a7fc6cd88c34fb2307a0be8"
BLUEPRINT_SOURCE_BLOB = "8d3a36211724f9d6002782a7fa05d707384124df"
BLUEPRINT_SOURCE_PATH = "tools/blueprint_head.py"

def blueprint_cycle_ready(receipt: dict[str, Any]) -> bool:
    """Review eligibility of this cycle's terminal receipt, NOT skill admission."""
    children = receipt.get("child_runs")
    return (receipt.get("schema") == RECEIPT_SCHEMA
            and type(receipt.get("authority_delta")) is int
            and receipt["authority_delta"] == 0
            and receipt.get("final_phase") == "COMPLETE"
            and receipt.get("terminal_reason") == "JANUS_SELECTED_COMPLETE"
            and isinstance(children, list) and len(children) >= 4
            and type(receipt.get("dispatch_count")) is int
            and receipt["dispatch_count"] == len(children)
            and all(isinstance(c, dict) and c.get("terminal") is True
                    and c.get("conclusion") == "success" for c in children))

def blueprint_cycle_review(receipt: dict[str, Any]) -> dict[str, Any]:
    """Call the pinned existing Blueprint on a real Conductor result.
    Failure is an explicit observational HOLD; never changes dispatch or training.
    No external model, no new workflow, no new permissions.
    """
    record = {"schema": "janus.conductor.blueprint_cycle_review.v1",
              "cycle_id": receipt.get("cycle_id"), "conductor_source_sha": receipt.get("source_sha"),
              "cycle_before_review_sha256": canonical_sha(receipt),
              "blueprint_main_sha": BLUEPRINT_MAIN_SHA, "blueprint_blob": BLUEPRINT_SOURCE_BLOB,
              "status": "HOLD", "authority_delta": 0, "training_admission": False,
              "production_admission": False, "provider_calls": 0,
              "scope": "TERMINAL_RECEIPT_ROUTING_ONLY", "invoked": False}
    try:
        import base64
        import sys
        endpoint = ("repos/Hawkar-usls/Demi_Head/contents/" + BLUEPRINT_SOURCE_PATH
                    + "?ref=" + BLUEPRINT_MAIN_SHA)
        response = subprocess.run(["gh", "api", "--method", "GET", endpoint],
                                  capture_output=True, timeout=15, check=True)
        if len(response.stdout) > 65536:
            raise ValueError("SOURCE_SIZE")
        source = json.loads(response.stdout)
        if (source.get("sha") != BLUEPRINT_SOURCE_BLOB or source.get("encoding") != "base64"
                or source.get("path") != BLUEPRINT_SOURCE_PATH):
            raise ValueError("SOURCE_ID")
        raw = base64.b64decode("".join(source["content"].split()), validate=True)
        if len(raw)>32768 or hashlib.sha1(b"blob "+str(len(raw)).encode()+bytes([0])+raw).hexdigest()!=BLUEPRINT_SOURCE_BLOB:
            raise ValueError("SOURCE_BLOB")
        ready = blueprint_cycle_ready(receipt)
        intent = {"condition": "cycle_complete", "if_true": "REVIEW_READY", "if_false": "HOLD"}
        # Original pure simulator; the child does not receive credentials or arbitrary instructions.
        with tempfile.TemporaryDirectory(prefix="janus-blueprint-cycle-") as work:
            root = pathlib.Path(work)
            script = root / "blueprint_head.py"
            script.write_bytes(raw)
            inp = root / "intent.json"
            inp.write_text(json.dumps(intent), encoding="utf-8")
            env = {"PATH": "/usr/bin:/bin", "HOME": work, "PYTHONDONTWRITEBYTECODE": "1"}
            compiled = subprocess.run([sys.executable, "-I", "-B", str(script), "compile", str(inp)],
                                      cwd=work, env=env, capture_output=True, timeout=5, check=True)
            graph = json.loads(compiled.stdout)
            graph_path = root / "graph.json"
            graph_path.write_text(json.dumps(graph), encoding="utf-8")
            record["invoked"] = True
            settled = subprocess.run([sys.executable, "-I", "-B", str(script), "simulate", str(graph_path),
                                      "--values", json.dumps({"cycle_complete": ready})],
                                      cwd=work, env=env, capture_output=True, timeout=5, check=True)
            result = json.loads(settled.stdout)
        expected = "REVIEW_READY" if ready else "HOLD"
        digest = canonical_sha(graph)
        if (result.get("graph_sha256") != digest or result.get("output") != [expected]
                or result.get("trace") != ["start", "branch", "yes" if ready else "no"]
                or result.get("runtime") != "LOCAL_IR_SIMULATOR"
                or result.get("external_effect") is not False or result.get("editor_compiled") is not False
                or type(result.get("authority_delta")) is not int or result["authority_delta"] != 0):
            raise ValueError("BLUEPRINT_RESULT")
        record.update(status="OBSERVED", graph_sha256=digest, source_sha256=hashlib.sha256(raw).hexdigest(),
                      input_cycle_complete=ready, output=expected, simulation=result)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.SubprocessError):
        record["reason"] = "BLUEPRINT_SOURCE_OR_EXECUTION_UNVERIFIED"
    return record

def main() -> int:
    ap = argparse.ArgumentParser(description="JANUS native-model Demiurge Conductor")
    ap.add_argument("--policy", default="demiurge/JANUS_CONDUCTOR_POLICY.json")
    ap.add_argument("--launcher-policy", default="demiurge/DEMIURGE_LAUNCHER_POLICY.json")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    ap.add_argument("--source-sha", default=os.environ.get("GITHUB_SHA", ""))
    ap.add_argument("--workflow-dir", default=".github/workflows")
    ap.add_argument("--checkpoint", default="janus_model/checkpoints/promoted.pt")
    ap.add_argument("--out-dir", default="demiurge/conductor/runs")
    ap.add_argument("--state-out", default="demiurge/conductor/state/JANUS_CONDUCTOR_STATE.json")
    ap.add_argument("--organism-audit-only", metavar="OUTPUT", help="Observe the real federation without dispatching workflows")
    ap.add_argument("--ego-shadow-outbox", action="store_true", help="Record one offline EGO diagnostic HOLD")
    ap.add_argument("--ego-source-dir")
    ap.add_argument("--ego-journal")
    ap.add_argument("--ego-journal-seal")
    ap.add_argument("--ego-previous-journal")
    ap.add_argument("--ego-previous-journal-seal")
    ap.add_argument("--ego-proposal-id")
    ap.add_argument("--ego-database")
    a = ap.parse_args()

    if a.ego_shadow_outbox:
        if not all((a.ego_source_dir, a.ego_journal, a.ego_journal_seal,
                    a.ego_previous_journal, a.ego_previous_journal_seal,
                    a.ego_proposal_id, a.ego_database, a.source_sha)):
            ap.error("EGO shadow outbox requires exact source, journal, seal, proposal, database and source SHA")
        from tools.conductor_ego_dormammu import SCOPE, intake
        report = intake(ego_directory=a.ego_source_dir, repository=pathlib.Path.cwd(),
                        journal_path=a.ego_journal, journal_seal=a.ego_journal_seal,
                        previous_journal_path=a.ego_previous_journal,
                        previous_journal_seal=a.ego_previous_journal_seal,
                        target_sha=a.source_sha, proposal_id=a.ego_proposal_id,
                        paths=SCOPE, database=a.ego_database)
        print(json.dumps(report, sort_keys=True))
        return 0

    if a.organism_audit_only:
        from tools.conductor_organism_observation import collect
        report = collect()
        from tools.conductor_four_scientific_gates_r1 import collect_four_gates
        report["four_scientific_gates_r1"] = collect_four_gates()
        output = pathlib.Path(a.organism_audit_only)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"organism_status": report["organism_status"], "member_count": report["member_count"], "observed_member_count": report["observed_member_count"], "dispatch_count": 0, "receipt": str(output)}, sort_keys=True))
        return 0

    if not a.repo or not re.fullmatch(r"[0-9a-f]{40}", a.source_sha or ""):
        raise SystemExit("CONDUCTOR_REPO_AND_EXACT_SOURCE_SHA_REQUIRED")
    policy = load_json(pathlib.Path(a.policy))
    launcher = load_json(pathlib.Path(a.launcher_policy))
    inventory_started = time.monotonic()
    active = gh_workflow_inventory(a.repo)
    # Both readers see the same initial inventory; combine only their own
    # explicit additions, keeping startup policy and dispatch order intact.
    with ThreadPoolExecutor(max_workers=2) as pool:
        key_future = pool.submit(key_observer_inventory, a.repo, active)
        startup_future = pool.submit(startup_workflow_inventory, a.repo, active, policy)
        key_rows, key_inventory = key_future.result()
        startup_rows, startup_inventory = startup_future.result()
    active = list(active)
    known_paths = {r.get("path") for r in active}
    for r in key_rows + startup_rows:
        if r.get("path") not in known_paths:
            active.append(r)
            known_paths.add(r.get("path"))
    print("CONDUCTOR_R35_INVENTORY_SECONDS=" + str(round(time.monotonic()-inventory_started, 3)), flush=True)
    predecessor = load_cycle_predecessor(
        a.source_sha, pathlib.Path(a.state_out), pathlib.Path(a.out_dir),
        expected_cycle=os.environ.get("CONDUCTOR_PARENT_CYCLE", ""),
        expected_digest=os.environ.get("CONDUCTOR_PARENT_RECEIPT", ""),
        expected_run=os.environ.get("CONDUCTOR_PARENT_RUN", ""),
        expected_state=os.environ.get("CONDUCTOR_PARENT_STATE", ""))
    if os.environ.get("CONDUCTOR_PARENT_CYCLE") and (predecessor is None or
            str(2 - predecessor["depth"]) != os.environ.get("CONDUCTOR_RELAY_REMAINING")):
        raise ValueError("CONDUCTOR_RELAY_DEPTH_BUDGET_MISMATCH")
    if predecessor is not None:
        print("CONDUCTOR_PREDECESSOR=" + json.dumps(predecessor, sort_keys=True), flush=True)
    receipt, state, rc = run_cycle(
        policy=policy, launcher_policy=launcher, repo=a.repo, source_sha=a.source_sha,
        workflow_dir=pathlib.Path(a.workflow_dir), active_rows=active,
        checkpoint=pathlib.Path(a.checkpoint),
        predecessor=predecessor,
    )
    receipt["lineage"] = {
        "schema": "janus.conductor.causal_lineage.v1",
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "runner_name": os.environ.get("RUNNER_NAME"),
        "depth": predecessor["depth"] if predecessor else 0,
        "predecessor": predecessor,
        "predecessor_in_decision_signals": predecessor is not None,
        "authority_delta": 0,
    }
    receipt["key_inventory"] = key_inventory
    receipt["startup_inventory"] = startup_inventory
    if (a.repo == "Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF") == "refs/heads/main"
            and os.environ.get("GITHUB_RUN_ID")):
        receipt["blueprint_cycle_review"] = blueprint_cycle_review(receipt)
        state["last_blueprint_review_status"] = receipt["blueprint_cycle_review"]["status"]
    state["last_receipt_sha256"] = canonical_sha(receipt)
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / f"{receipt['cycle_id']}.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    state_path = pathlib.Path(a.state_out)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "PASS" if rc == 0 else "STOPPED_FAIL_CLOSED",
        "cycle_id": receipt["cycle_id"],
        "dispatch_count": receipt["dispatch_count"],
        "final_phase": receipt["final_phase"],
        "terminal_reason": receipt["terminal_reason"],
        "receipt": receipt_path.as_posix(),
        "authority_delta": 0,
    }, ensure_ascii=False, sort_keys=True))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
