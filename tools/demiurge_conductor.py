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


def bounded_signal(path: str) -> dict[str, Any]:
    raw: bytes | None = None
    p = subprocess.run(["git", "show", f"origin/main:{path}"], capture_output=True)
    if p.returncode == 0:
        raw = p.stdout
    else:
        local = pathlib.Path(path)
        if local.is_file():
            raw = local.read_bytes()
    if raw is None:
        return {"path": path, "state": "MISSING"}
    return summarize_signal(path, raw)


def summarize_signal(path: str, raw: bytes) -> dict[str, Any]:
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
        "summary": {k: obj[k] for k in keys if k in obj and isinstance(obj[k], (str, int, float, bool, type(None)))},
    }


def refresh_signals(policy: dict[str, Any]) -> list[dict[str, Any]]:
    subprocess.run(["git", "fetch", "origin", "main"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return [bounded_signal(str(path)) for path in policy.get("state_inputs") or []]


class ExactSignalCache:
    """Only reuse parsed summaries of identical immutable Git blobs; no stale fallback."""
    def __init__(self):
        self.cache = {}
        self.hits = 0
        self.misses = 0
        self.source_sha = None

    def read(self, head, paths):
        if not re.fullmatch(r"[0-9a-f]{40}", head):
            raise RuntimeError("SIGNAL_HEAD_UNKNOWN")
        paths = list(paths)
        if len(paths) > 64 or len(set(paths)) != len(paths):
            raise RuntimeError("SIGNAL_PATH_BOUND")
        listing = subprocess.check_output(["git", "ls-tree", "-z", head, "--", *paths], timeout=30)
        entries = {}
        for line in listing.split(b"\0"):
            if not line:
                continue
            info, path = line.split(b"\t", 1)
            mode, kind, blob = info.decode("ascii").split()
            path = path.decode("utf-8")
            if path not in paths or path in entries or kind != "blob" or mode not in ("100644", "100755") or not re.fullmatch(r"[0-9a-f]{40}", blob):
                raise RuntimeError("SIGNAL_TREE_ENTRY_INVALID")
            entries[path] = blob
        result = []
        for path in paths:
            blob = entries.get(path)
            if blob is None:
                self.cache.pop(path, None)
                result.append({"path": path, "state": "MISSING"})
                self.misses += 1
                continue
            previous = self.cache.get(path)
            if previous is not None and previous[0] == blob:
                self.hits += 1
                result.append(previous[1])
                continue
            size = int(subprocess.check_output(["git", "cat-file", "-s", blob], timeout=30))
            if not 0 <= size <= 8*1024*1024:
                raise RuntimeError("SIGNAL_BLOB_BOUND")
            raw = subprocess.check_output(["git", "cat-file", "blob", blob], timeout=30)
            if len(raw) != size or hashlib.sha1(("blob %d" % size).encode()+b"\0"+raw).hexdigest()!=blob:
                raise RuntimeError("SIGNAL_BLOB_MISMATCH")
            row = summarize_signal(path, raw)
            self.cache[path] = (blob, row)
            self.misses += 1
            result.append(row)
        self.cache = {k:v for k,v in self.cache.items() if k in paths}
        self.source_sha = head
        return result

    def refresh(self, policy):
        subprocess.run(["git","fetch","--no-tags","origin","main"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        head = subprocess.check_output(["git","rev-parse","origin/main"], text=True, timeout=30).strip()
        return self.read(head, [str(x) for x in policy.get("state_inputs") or []])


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


def select_admitted_transition(checkpoint, prompt, candidates, *, current_phase, history, policy):
    """Do not pretend a forced policy transition was chosen by neural inference."""
    if not candidates:
        raise RuntimeError("CONDUCTOR_NO_ADMITTED_BUTTONS")
    if len(candidates) == 1:
        chosen = candidates[0]
        return chosen, [dict(chosen, raw_nll=None, policy_penalty_nll=None, adjusted_nll=None)], "POLICY_SINGLETON"
    chosen, scores = native_select(checkpoint, prompt, candidates, current_phase=current_phase, history=history, policy=policy)
    return chosen, scores, "NATIVE_MULTI_CHOICE"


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
            require(tr["id"]==tid and tr["head_sha"]==persisted and tr["head_branch"]=="main"
                    and tr["path"]==".github/workflows/janus-native-model.yml" and tr["event"]=="workflow_dispatch"
                    and tr["head_repository"]["full_name"]==repo,"THINK_METADATA_MISMATCH")
            git("fetch","origin","main")
            git("merge-base","--is-ancestor",source_sha,dispatch_sha)
            git("merge-base","--is-ancestor",dispatch_sha,computation_base)
            git("merge-base","--is-ancestor",computation_base,persisted)
            require(git("rev-parse",computation_base+":.github/workflows/janus-research-spine.yml")==policy["workflow_blob_pins"]["janus-research-spine.yml"],"SENSE_WORKFLOW_PIN_CHANGED")
            require(git("rev-parse",persisted+":.github/workflows/janus-native-model.yml")==
                    policy["workflow_blob_pins"]["janus-native-model.yml"],"THINK_WORKFLOW_PIN_CHANGED")
            path="janus_model/state/JANUS_RESEARCH_SPINE.json"
            require(json.loads(git("show",persisted+":"+path))["context_sha256"]==context,"PERSISTED_CONTEXT_MISMATCH")
            result=wait_run(repo,tid,int(policy.get("wait_timeout_seconds",900)),int(policy.get("poll_interval_seconds",10)))
            require(result.get("terminal") is True and result.get("conclusion")=="success"
                    and result.get("headSha")==persisted,"THINK_NOT_SUCCESS")
            download(tid,f"janus-native-model-{tid}",root/"think",100000000)
            brain=read_one(root/"think","brain-base.json")
            brain_sha=brain["head_sha"]
            require(re.fullmatch(r"[0-9a-f]{40}",brain_sha),"THINK_BRAIN_SHA_INVALID")
            git("fetch","origin","main")
            git("merge-base","--is-ancestor",persisted,brain_sha)
            require(json.loads(git("show",brain_sha+":"+path))["context_sha256"]==context,"THINK_CONTEXT_SUPERSEDED")
            guard=read_one(root/"think","persist-guard.json")
            require(guard.get("status")=="FRESH_BRAIN_BASE" and guard.get("downstream_persisted") is True,
                    "THINK_PERSISTENCE_UNVERIFIED")
            inference=list((root/"think").rglob("native-inference.txt"))
            require(len(inference)==1 and inference[0].stat().st_size>0,"THINK_INFERENCE_MISSING")
            return dict(hold,status="CAUSAL_HANDOFF_VERIFIED",conclusion="success",terminal=True,
                        run_id=tid,sense_run_id=sid,child_head_sha=persisted,brain_base_sha=brain_sha,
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


def dispatch_and_wait(
    *, chosen: dict[str, Any], repo: str, source_sha: str,
    launcher_policy: dict[str, Any], policy: dict[str, Any], prompt: str,
) -> dict[str, Any]:
    workflow = str(chosen["workflow"])
    if policy.get("startup_sequence"):
        try:
            phase_source_sha = fresh_dispatch_source(source_sha, workflow, policy)
        except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
            return {"workflow": workflow, "phase": chosen["phase"], "status": "PHASE_SOURCE_HOLD", "reason": str(exc)[:300], "conclusion": "unknown", "terminal": False}
        # A schedule or an upstream organ may already have started this exact workflow.
        # Observe instead of triggering a duplicate. This is not causal dispatch evidence.
        q = subprocess.run(["gh", "run", "list", "--repo", repo, "--workflow", workflow, "--branch", "main", "--limit", "20", "--json", "databaseId,status,headSha"], text=True, capture_output=True, timeout=30)
        if q.returncode != 0:
            return {"workflow": workflow, "phase": chosen["phase"], "status": "ACTIVE_INVENTORY_HOLD", "conclusion": "unknown", "terminal": False}
        active = [x for x in json.loads(q.stdout) if x["status"] != "completed"]
        if len(active) > 1:
            return {"workflow": workflow, "phase": chosen["phase"], "status": "AMBIGUOUS_ACTIVE_RUN_HOLD", "conclusion": "unknown", "terminal": False}
        if active:
            if active[0].get("headSha") != phase_source_sha:
                return {"workflow": workflow, "phase": chosen["phase"], "status": "ACTIVE_OTHER_SOURCE_HOLD", "run_id": active[0]["databaseId"], "conclusion": "unknown", "terminal": False}
            rid = active[0]["databaseId"]
            result = wait_run(repo, rid, int(policy.get("wait_timeout_seconds", 900)), int(policy.get("poll_interval_seconds", 10)))
            return {"workflow": workflow, "phase": chosen["phase"], "status": "EXISTING_RUN_OBSERVED_NOT_DISPATCHED", "run_id": rid, "conclusion": result.get("conclusion"), "terminal": result.get("terminal") is True, "child_head_sha": result.get("headSha"), "child_url": result.get("url")}
    else:
        phase_source_sha = source_sha
    before = list_workflow_run_ids(repo, workflow)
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


def run_cycle(
    *, policy: dict[str, Any], launcher_policy: dict[str, Any], repo: str,
    source_sha: str, workflow_dir: pathlib.Path, active_rows: list[dict[str, Any]],
    checkpoint: pathlib.Path,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    validate_policy(policy)
    cycle_id = f"demiurge-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{source_sha[:8]}"
    current_phase = "START"
    used: set[str] = set()
    history: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    max_steps = int(policy["max_steps_per_cycle"])
    terminal_reason = "STEP_BUDGET_EXHAUSTED"
    # Keep the original full checkpoint admission even if every choice is forced.
    from janus_model.train_registry import load_checkpoint
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    load_checkpoint(checkpoint, expected_sha256=checkpoint_sha)
    signal_cache = ExactSignalCache()
    metrics = {"singleton_transitions":0,"native_multichoice_transitions":0,"signal_refresh_ns":0,"decision_ns":0}

    for step in range(max_steps):
        started = time.perf_counter_ns()
        try:
            signals = signal_cache.refresh(policy)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError):
            terminal_reason = "SIGNAL_REFRESH_UNKNOWN__STOP_FAIL_CLOSED"
            break
        metrics["signal_refresh_ns"] += time.perf_counter_ns()-started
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
        started = time.perf_counter_ns()
        chosen, scores, method = select_admitted_transition(
            checkpoint, prompt, candidates,
            current_phase=current_phase, history=history, policy=policy,
        )
        metrics["decision_ns"] += time.perf_counter_ns()-started
        metrics["singleton_transitions" if method=="POLICY_SINGLETON" else "native_multichoice_transitions"] += 1
        decision = {
            "selection_method": method,
            "signal_source_sha": signal_cache.source_sha,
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
        if startup and chosen["workflow"] == "janus-native-model.yml" and history and history[-1].get("workflow") == "janus-research-spine.yml":
            result = follow_research_handoff(repo, source_sha, history[-1], policy)
        else:
            result = dispatch_and_wait(
                chosen=chosen, repo=repo, source_sha=source_sha,
                launcher_policy=launcher_policy, policy=policy, prompt=prompt,
            )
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

    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=checkpoint_sha:
        terminal_reason="CHECKPOINT_CHANGED__STOP_FAIL_CLOSED"
    metrics.update(signal_cache_hits=signal_cache.hits, signal_cache_misses=signal_cache.misses)
    authority = policy["authority"]
    receipt = {
        "metabolism_metrics": metrics,
        "schema": RECEIPT_SCHEMA,
        "cycle_id": cycle_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repository": repo,
        "source_sha": source_sha,
        "native_checkpoint_sha256": checkpoint_sha,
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
    """Resolve exact startup controls even when the 200-entry bulk list is truncated."""
    known = normalize_active(rows)
    observed = []
    for filename in policy.get("startup_sequence") or []:
        if filename in known:
            observed.append({"workflow": filename, "state": known[filename]["state"], "source": "bulk"})
            continue
        try:
            p = subprocess.run(["gh", "api", f"repos/{repo}/actions/workflows/{filename}"],
                               capture_output=True, text=True, timeout=30)
            obj = json.loads(p.stdout) if p.returncode == 0 else {}
        except (ValueError, OSError, subprocess.SubprocessError):
            obj = {}
        valid = isinstance(obj, dict) and obj.get("path") == ".github/workflows/" + filename
        state = obj.get("state", "UNKNOWN") if valid else "UNKNOWN"
        observed.append({"workflow": filename, "state": state, "source": "targeted"})
        if state == "active":
            rows = rows + [{"path": obj["path"], "name": str(obj.get("name") or filename), "state": "active"}]
    return rows, observed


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
    a = ap.parse_args()

    if a.organism_audit_only:
        from tools.conductor_organism_observation import collect
        report = collect()
        output = pathlib.Path(a.organism_audit_only)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"organism_status": report["organism_status"], "member_count": report["member_count"], "observed_member_count": report["observed_member_count"], "dispatch_count": 0, "receipt": str(output)}, sort_keys=True))
        return 0

    if not a.repo or not re.fullmatch(r"[0-9a-f]{40}", a.source_sha or ""):
        raise SystemExit("CONDUCTOR_REPO_AND_EXACT_SOURCE_SHA_REQUIRED")
    policy = load_json(pathlib.Path(a.policy))
    launcher = load_json(pathlib.Path(a.launcher_policy))
    active, key_inventory = key_observer_inventory(a.repo, gh_workflow_inventory(a.repo))
    active, startup_inventory = startup_workflow_inventory(a.repo, active, policy)
    receipt, state, rc = run_cycle(
        policy=policy, launcher_policy=launcher, repo=a.repo, source_sha=a.source_sha,
        workflow_dir=pathlib.Path(a.workflow_dir), active_rows=active,
        checkpoint=pathlib.Path(a.checkpoint),
    )
    receipt["key_inventory"] = key_inventory
    receipt["startup_inventory"] = startup_inventory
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
