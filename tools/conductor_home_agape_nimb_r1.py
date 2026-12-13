"""Bind fresh HOME events to the existing AGAPE and NIMB mechanisms."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import urllib.request
import zipfile
from pathlib import Path
from pathlib import PurePosixPath
from urllib.parse import quote

from janus_model.extensions.semantic_synthesis_context import canonical_bytes, sha256_bytes
from janus_model.extensions.temporal_address import seal, verified
from tools.conductor_organism_observation import gh_read

HOME_REPOSITORY = "Hawkar-usls/Hawkar-usls"
HOME_BRANCH = "janus/activator-state"
HOME_BASE_COMMIT = "b150fbc7330e446022cb0a47ab8a1f8516e1bd33"
PREVIOUS_STIMULUS = "stim-819da12c4a80fefbc761e00e224c430c53f6119e60d8f94e436c332069f3d9cb"
HOME_RESIDENT_REPOSITORY = "Hawkar-usls/Janus_Genesis"
HOME_RESIDENT_WORKFLOW_ID = 335583792
HOME_RESIDENT_WORKFLOW_PATH = ".github/workflows/janus-git-habitat-resident-v18-7-52.yml"
HOME_RESIDENT_RUN_WATERMARK = 49134841859
HOME_RESIDENT_ARTIFACT_PREFIX = "janus-git-habitat-resident-v18-7-52-"
CYCLE_PREFIX = "state/activator/constellation/cycles/"
CYCLE_PATH = re.compile(r"state/activator/constellation/cycles/stim-[0-9a-f]{64}\.json")
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
MAX_CYCLE_BYTES = 64 * 1024
MAX_ARTIFACT_BYTES = 256 * 1024
MAX_ARTIFACT_UNPACKED_BYTES = 4 * 1024 * 1024
MAX_ARTIFACT_FILES = 128
MAX_ARTIFACT_MEMBER_BYTES = 256 * 1024
MAX_SOURCE_FILE_BYTES = 256 * 1024
MAX_RESIDENT_RUN_PAGES = 20
MAX_RESIDENT_INTAKE_HOLDS = 3
EYE_R3_ROOT = Path("demiurge/conductor/state/INAIHR_SOURCE_WITNESS_R2/eye-r3")
INAIHR_CONTEXT = Path("janus_model/state/JANUS_SEMANTIC_SYNTHESIS_CONTEXT.json")
AGAPE_RULE_SOURCE = "tools/conductor_agape_swarm_closed_loop_r1.py"
AGAPE_RULE_NAME = "INHERITED_R7_DEFICIT_RULE"
AGAPE_POLICY_SHA256 = "d02620d0392c0bf87702f2b9606ad601679d76ed2562cb82588b9e1a84cc9744"
AGAPE_POLICY_PATH = Path("janus_model/state/population-r7/cycles/3-49013162574/plan.json")
NIMB_TRANSPORT_SOURCE = "tools/conductor_nimb_swarm_peer_exchange_r1.py"
RECEIPT_ROOT = Path("demiurge/conductor/state/HOME_AGAPE_NIMB_R1")
NIMB_PROTOCOL = (
    "https://github.com/Hawkar-usls/janus-meta-registry/blob/"
    "691aacd08e4573d9af84e0b0003d15d15589476b/"
    "data/JANUS-NIMB-SWARM-PEER-EXCHANGE-R1-PROTOCOL-2026-12-13.json"
)


def hold(status: str, **fields) -> dict:
    return {
        "status": status,
        "home": None,
        "eye_r3": None,
        "agape": {
            "rule": AGAPE_RULE_NAME,
            "rule_source": AGAPE_RULE_SOURCE,
            "policy_sha256": AGAPE_POLICY_SHA256,
            "fresh_target_task": None,
            "demand": None,
            "status": "HOLD_FRESH_HOME_TASK_REQUIRED",
        },
        "nimb": {
            "transport_source": NIMB_TRANSPORT_SOURCE,
            "protocol": NIMB_PROTOCOL,
            "transfer_attempted": False,
            "consumer_receipt_sha256": None,
            "status": "HOLD_NO_AGENT_DEMAND",
        },
        "authority": False,
        "gradient_updates_new": 0,
        "gs_delta": 0,
        **fields,
    }


class HomeEvidenceError(ValueError):
    def __init__(self, status: str, home: dict | None = None):
        super().__init__(status)
        self.status = status
        self.home = home


def strict_json(raw: bytes) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    def reject_constant(_value):
        raise ValueError("NONFINITE_JSON")

    obj = json.loads(raw, object_pairs_hook=pairs, parse_constant=reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("HOME_CYCLE_NOT_OBJECT")
    return obj


def verify_cycle(read, head: str, path: str) -> dict:
    if not CYCLE_PATH.fullmatch(path):
        raise ValueError("HOME_CYCLE_PATH")
    response = read(
        f"repos/{HOME_REPOSITORY}/contents/{quote(path, safe='/')}?ref={head}"
    )
    if not isinstance(response, dict) or response.get("path") != path:
        raise ValueError("HOME_CYCLE_UNAVAILABLE")
    if response.get("type") != "file" or response.get("encoding") != "base64":
        raise ValueError("HOME_CYCLE_ENCODING")
    blob = response.get("sha")
    size = response.get("size")
    content = response.get("content")
    if (not isinstance(blob, str) or not HEX40.fullmatch(blob)
            or type(size) is not int or not 0 < size <= MAX_CYCLE_BYTES
            or not isinstance(content, str)
            or len(content) > 4 * ((MAX_CYCLE_BYTES + 2) // 3) + 4096):
        raise ValueError("HOME_CYCLE_BOUND")
    raw = base64.b64decode("".join(content.split()), validate=True)
    if len(raw) != size:
        raise ValueError("HOME_CYCLE_SIZE")
    actual_blob = hashlib.sha1(
        b"blob " + str(len(raw)).encode() + b"\0" + raw
    ).hexdigest()
    if actual_blob != blob:
        raise ValueError("HOME_CYCLE_GIT_BLOB")
    cycle = strict_json(raw)
    stimulus_id = path.rsplit("/", 1)[-1][:-5]
    if (cycle.get("schema") != "janus.constellation.cycle_receipt.v1"
            or cycle.get("stimulus_id") != stimulus_id
            or stimulus_id == PREVIOUS_STIMULUS
            or cycle.get("state") != "CLOSED_AT_HOME"
            or cycle.get("dispatch_authorized") is not False
            or cycle.get("external_effect_authorized") is not False):
        raise ValueError("HOME_CYCLE_IDENTITY_OR_STATE")
    for field in ("event_id", "cycle_receipt_hash", "stimulus_receipt_hash",
                  "runtime_receipt_hash", "model_digest"):
        if not isinstance(cycle.get(field), str) or not HEX64.fullmatch(cycle[field]):
            raise ValueError("HOME_CYCLE_HASH:" + field)
    return {
        "repository": HOME_REPOSITORY,
        "branch": HOME_BRANCH,
        "commit": head,
        "path": path,
        "git_blob": blob,
        "size_bytes": len(raw),
        "stimulus_id": stimulus_id,
        "event_id": cycle["event_id"],
        "stimulus_receipt_hash": cycle["stimulus_receipt_hash"],
        "cycle_receipt_hash": cycle["cycle_receipt_hash"],
        "state": cycle["state"],
        "terminal": cycle.get("terminal"),
        "next_gate": cycle.get("next_gate"),
    }


def download_action_artifact(artifact_id: int) -> bytes:
    url = (
        f"https://api.github.com/repos/{HOME_RESIDENT_REPOSITORY}"
        f"/actions/artifacts/{artifact_id}/zip"
    )
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "janus-home-evidence-reader",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read(MAX_ARTIFACT_BYTES + 1)
    if not 0 < len(raw) <= MAX_ARTIFACT_BYTES:
        raise HomeEvidenceError("HOLD_HOME_ACTION_ARTIFACT_BOUND")
    return raw


def verified_artifact_members(raw: bytes, metadata: dict) -> dict[str, bytes]:
    artifact_id = metadata.get("id")
    size = metadata.get("size_in_bytes")
    digest = metadata.get("digest")
    if (type(artifact_id) is not int or type(size) is not int
            or not 0 < size <= MAX_ARTIFACT_BYTES
            or len(raw) != size
            or not isinstance(digest, str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
            or hashlib.sha256(raw).hexdigest() != digest[7:]):
        raise HomeEvidenceError("HOLD_HOME_ACTION_ARTIFACT_DIGEST")

    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            if not 0 < len(infos) <= MAX_ARTIFACT_FILES:
                raise HomeEvidenceError("HOLD_HOME_ACTION_ARTIFACT_FILE_COUNT")
            total_size = 0
            selected = {}
            allowed = {
                "resident-live-run.json",
                "resident-pre-state.json",
                "ollama-version.txt",
                "ollama-list.txt",
            }
            for info in infos:
                member_path = PurePosixPath(info.filename)
                mode = info.external_attr >> 16
                if (member_path.is_absolute()
                        or "\\" in info.filename
                        or ".." in member_path.parts
                        or (mode & 0o170000) == 0o120000
                        or info.file_size < 0
                        or info.file_size > MAX_ARTIFACT_MEMBER_BYTES):
                    raise HomeEvidenceError("HOLD_HOME_ACTION_ARTIFACT_MEMBER")
                total_size += info.file_size
                if total_size > MAX_ARTIFACT_UNPACKED_BYTES:
                    raise HomeEvidenceError("HOLD_HOME_ACTION_ARTIFACT_UNPACKED_BOUND")
                name = member_path.name
                if name not in allowed:
                    continue
                if name in selected:
                    raise HomeEvidenceError("HOLD_HOME_ACTION_ARTIFACT_DUPLICATE_MEMBER")
                payload = archive.read(info)
                if len(payload) != info.file_size:
                    raise HomeEvidenceError("HOLD_HOME_ACTION_ARTIFACT_MEMBER_SIZE")
                selected[name] = payload
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        raise HomeEvidenceError("HOLD_HOME_ACTION_ARTIFACT_ZIP") from exc

    if set(selected) != {
        "resident-live-run.json",
        "resident-pre-state.json",
        "ollama-version.txt",
        "ollama-list.txt",
    }:
        raise HomeEvidenceError("HOLD_HOME_ACTION_ARTIFACT_MEMBERS")
    return selected


def verify_git_source_file(read, commit: str, path: str) -> dict:
    response = read(
        f"repos/{HOME_RESIDENT_REPOSITORY}/contents/{quote(path, safe='/')}?ref={commit}"
    )
    if (not isinstance(response, dict) or response.get("path") != path
            or response.get("type") != "file" or response.get("encoding") != "base64"):
        raise HomeEvidenceError("HOLD_HOME_ACTION_SOURCE_FILE")
    blob = response.get("sha")
    size = response.get("size")
    content = response.get("content")
    if (not isinstance(blob, str) or not HEX40.fullmatch(blob)
            or type(size) is not int or not 0 < size <= MAX_SOURCE_FILE_BYTES
            or not isinstance(content, str)):
        raise HomeEvidenceError("HOLD_HOME_ACTION_SOURCE_FILE_BOUND")
    try:
        raw = base64.b64decode("".join(content.split()), validate=True)
    except (ValueError, TypeError) as exc:
        raise HomeEvidenceError("HOLD_HOME_ACTION_SOURCE_FILE_ENCODING") from exc
    if (len(raw) != size
            or hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != blob):
        raise HomeEvidenceError("HOLD_HOME_ACTION_SOURCE_GIT_BLOB")
    return {
        "path": path,
        "git_blob": blob,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
    }


def known_resident_runs(receipt_root: Path) -> tuple[set[int], dict[int, int]]:
    if not receipt_root.exists():
        return set(), {}
    files = sorted(receipt_root.glob("*.json"))
    if len(files) > 10_000:
        raise HomeEvidenceError("HOLD_HOME_PRIOR_RECEIPT_BOUND")
    seen = set()
    holds = {}
    for path in files:
        try:
            receipt = strict_json(path.read_bytes())
        except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HomeEvidenceError("HOLD_HOME_PRIOR_RECEIPT_INVALID") from exc
        if not verified(receipt):
            raise HomeEvidenceError("HOLD_HOME_PRIOR_RECEIPT_INVALID")
        home = receipt.get("home")
        if isinstance(home, dict) and home.get("source_kind") == "ACTIONS_ARTIFACT_FAILURE":
            run_id = home.get("run_id")
            if type(run_id) is not int or run_id <= HOME_RESIDENT_RUN_WATERMARK:
                raise HomeEvidenceError("HOLD_HOME_PRIOR_RECEIPT_INVALID")
            agape = receipt.get("agape")
            task = agape.get("fresh_target_task") if isinstance(agape, dict) else None
            if (receipt.get("status") == "HOLD_AGENT_OWN_ATTEMPT_REQUIRED"
                    and isinstance(receipt.get("eye_r3"), dict)
                    and isinstance(agape, dict)
                    and isinstance(agape.get("policy"), dict)
                    and agape["policy"].get("sha256") == AGAPE_POLICY_SHA256
                    and isinstance(task, dict)
                    and task.get("status") == "READY_FOR_AGENT_OWN_ATTEMPT"
                    and task.get("source_event_id") == home.get("event_id")):
                seen.add(run_id)
            else:
                holds[run_id] = holds.get(run_id, 0) + 1
    return seen, holds


def target_task(source: dict) -> dict:
    members = source["artifact_members"]
    facts = source["failure"]
    core = {
        "schema": "janus.home.target_task.r1",
        "task_type": "SAFE_FAILURE_DIAGNOSIS",
        "source_event_id": source["event_id"],
        "observation": {
            "failure_code": facts["failure_code"],
            "provider_failure_code": facts["provider_failure_code"],
            "underlying_exception_type": facts["capability_outcome_underlying_exception_type"],
            "provider_call_may_have_been_entered": facts["model_provider_call_may_have_been_entered"],
            "external_effect_executed": facts["resident_choice_external_effect_executed"],
        },
        "known_facts": [
            f"The pinned HOME resident workflow recorded {facts['provider_failure_code']}.",
            "The failure receipt contains no raw exception message or model output.",
            "The failed cycle was not promoted and automatic retry was not permitted.",
        ],
        "unknowns": [
            "The provider-side root cause.",
            "Whether the failed call reached model inference.",
            "Which additional observation would distinguish plausible causes.",
        ],
        "objective": (
            "Determine whether the preserved evidence supports a root-cause diagnosis; "
            "otherwise identify the smallest safe, non-repeating observation that would "
            "distinguish plausible causes."
        ),
        "constraints": [
            "Do not retry or replay the failed resident cycle.",
            "Do not infer the missing provider exception or model output.",
            "Do not authorize an external effect or alter model weights.",
        ],
        "evidence": {
            "workflow_run_id": source["run_id"],
            "workflow_commit": source["source_commit"],
            "artifact_id": source["artifact_id"],
            "artifact_sha256": source["artifact_sha256"],
            "artifact_members": {
                name: {"sha256": row["sha256"], "size_bytes": row["size_bytes"]}
                for name, row in members.items()
            },
            "source_files": source["source_files"],
        },
        "outcome": None,
    }
    return {
        **core,
        "task_id": sha256_bytes(canonical_bytes(core)),
        "status": "READY_FOR_AGENT_OWN_ATTEMPT",
    }


def observe_resident_failure(read=gh_read, *, receipt_root: Path = RECEIPT_ROOT,
                             downloader=download_action_artifact) -> dict | None:
    workflow = read(
        f"repos/{HOME_RESIDENT_REPOSITORY}/actions/workflows/{HOME_RESIDENT_WORKFLOW_ID}"
    )
    if (not isinstance(workflow, dict)
            or workflow.get("id") != HOME_RESIDENT_WORKFLOW_ID
            or workflow.get("path") != HOME_RESIDENT_WORKFLOW_PATH):
        raise HomeEvidenceError("HOLD_HOME_ACTIONS_WORKFLOW_UNAVAILABLE")

    known, holds = known_resident_runs(receipt_root)
    endpoint = (
        f"repos/{HOME_RESIDENT_REPOSITORY}/actions/workflows/{HOME_RESIDENT_WORKFLOW_ID}"
        "/runs?branch=main&status=completed&per_page=100"
    )
    candidates = []
    previous_run_id = None
    for page in range(1, MAX_RESIDENT_RUN_PAGES + 1):
        run_list = read(endpoint if page == 1 else endpoint + f"&page={page}")
        runs = run_list.get("workflow_runs") if isinstance(run_list, dict) else None
        if (not isinstance(runs, list) or type(run_list.get("total_count")) is not int
                or run_list["total_count"] < len(runs) or len(runs) > 100):
            raise HomeEvidenceError("HOLD_HOME_ACTIONS_RUN_LIST_UNAVAILABLE")
        for run in runs:
            if not isinstance(run, dict) or type(run.get("id")) is not int:
                raise HomeEvidenceError("HOLD_HOME_ACTIONS_RUN_LIST_INVALID")
            run_id = run["id"]
            if previous_run_id is not None and run_id >= previous_run_id:
                raise HomeEvidenceError("HOLD_HOME_ACTIONS_RUN_LIST_ORDER")
            previous_run_id = run_id
            if run_id <= HOME_RESIDENT_RUN_WATERMARK or run_id in known:
                continue
            if (run.get("workflow_id") != HOME_RESIDENT_WORKFLOW_ID
                    or run.get("head_branch") != "main"
                    or run.get("event") != "schedule"
                    or run.get("status") != "completed"
                    or run.get("conclusion") != "failure"
                    or not isinstance(run.get("head_sha"), str)
                    or not HEX40.fullmatch(run["head_sha"])):
                continue
            repo = run.get("head_repository")
            if not isinstance(repo, dict) or repo.get("full_name") != HOME_RESIDENT_REPOSITORY:
                continue
            candidates.append(run)
        if len(runs) < 100 or any(run["id"] <= HOME_RESIDENT_RUN_WATERMARK for run in runs):
            break
    else:
        raise HomeEvidenceError("HOLD_HOME_ACTIONS_RUN_PAGE_BOUND")
    exhausted = [run for run in candidates
                 if holds.get(run["id"], 0) >= MAX_RESIDENT_INTAKE_HOLDS]
    candidates = [run for run in candidates
                  if holds.get(run["id"], 0) < MAX_RESIDENT_INTAKE_HOLDS]
    if not candidates and exhausted:
        run = min(exhausted, key=lambda row: row["id"])
        raise HomeEvidenceError("HOLD_HOME_INTAKE_RETRY_BUDGET", {
            "source_kind": "ACTIONS_ARTIFACT_FAILURE",
            "repository": HOME_RESIDENT_REPOSITORY,
            "workflow_id": HOME_RESIDENT_WORKFLOW_ID,
            "workflow_path": HOME_RESIDENT_WORKFLOW_PATH,
            "run_id": run["id"],
            "source_commit": run["head_sha"],
            "event": run["event"],
            "created_at": run.get("created_at"),
        })
    if not candidates:
        return None

    run = min(candidates, key=lambda row: row["id"])
    run_id = run["id"]
    commit = run["head_sha"]
    partial = {
        "source_kind": "ACTIONS_ARTIFACT_FAILURE",
        "repository": HOME_RESIDENT_REPOSITORY,
        "workflow_id": HOME_RESIDENT_WORKFLOW_ID,
        "workflow_path": HOME_RESIDENT_WORKFLOW_PATH,
        "run_id": run_id,
        "source_commit": commit,
        "event": run["event"],
        "created_at": run.get("created_at"),
    }
    artifacts = read(f"repos/{HOME_RESIDENT_REPOSITORY}/actions/runs/{run_id}/artifacts")
    artifact_rows = artifacts.get("artifacts") if isinstance(artifacts, dict) else None
    if not isinstance(artifact_rows, list):
        raise HomeEvidenceError("HOLD_HOME_ACTIONS_ARTIFACT_LIST", partial)
    expected_name = HOME_RESIDENT_ARTIFACT_PREFIX + str(run_id)
    matches = [
        row for row in artifact_rows
        if isinstance(row, dict) and row.get("name") == expected_name
    ]
    if len(matches) != 1:
        raise HomeEvidenceError("HOLD_HOME_ACTIONS_ARTIFACT_MISSING_OR_AMBIGUOUS", partial)
    metadata = matches[0]
    if (metadata.get("expired") is not False
            or not isinstance(metadata.get("workflow_run"), dict)
            or metadata["workflow_run"].get("id") != run_id):
        raise HomeEvidenceError("HOLD_HOME_ACTIONS_ARTIFACT_EXPIRED_OR_UNBOUND", partial)
    artifact_id = metadata.get("id")
    if type(artifact_id) is not int:
        raise HomeEvidenceError("HOLD_HOME_ACTIONS_ARTIFACT_ID", partial)
    try:
        archive = downloader(artifact_id)
    except (OSError, TimeoutError, HomeEvidenceError) as exc:
        raise HomeEvidenceError("HOLD_HOME_ACTIONS_ARTIFACT_DOWNLOAD", partial) from exc
    try:
        members = verified_artifact_members(archive, metadata)
    except HomeEvidenceError as exc:
        raise HomeEvidenceError(exc.status, partial) from exc

    try:
        failure_raw = members["resident-live-run.json"]
        pre_raw = members["resident-pre-state.json"]
        failure = strict_json(failure_raw)
        pre = strict_json(pre_raw)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HomeEvidenceError("HOLD_HOME_ACTIONS_FAILURE_RECEIPT", partial) from exc
    cycle_id = failure.get("cycle_id")
    cycle_match = re.fullmatch(r"cycle-(\d{8})-[0-9a-f]{12}", cycle_id or "")
    if (failure.get("schema") != "janus.genesis.git_habitat.resident_cycle_failure.v1"
            or failure.get("status") != "FAILED_NOT_FOR_REMOTE_PROMOTION"
            or failure.get("failure_code") != "CapabilityOutcomeUndetermined"
            or not isinstance(failure.get("provider_failure_code"), str)
            or not re.fullmatch(r"RESIDENT_OLLAMA_HTTP_[45]\d\d", failure["provider_failure_code"])
            or failure.get("capability_outcome_underlying_exception_type") != "ResidentProviderError"
            or failure.get("model_provider_call_may_have_been_entered") is not True
            or failure.get("automatic_retry_permission") is not False
            or failure.get("raw_exception_message_logged") is not False
            or failure.get("raw_model_output_logged") is not False
            or failure.get("raw_model_output_stored") is not False
            or failure.get("resident_choice_external_effect_executed") is not False
            or not isinstance(cycle_match, re.Match)
            or type(pre.get("pulse_count")) is not int
            or type(pre.get("wake_count")) is not int
            or type(pre.get("sleep_count")) is not int
            or type(pre.get("event_count")) is not int
            or type(pre.get("last_event_hash")) is not str
            or int(cycle_match.group(1)) != pre["pulse_count"] + 1
            or min(pre["pulse_count"], pre["wake_count"], pre["sleep_count"],
                   pre["event_count"]) < 0
            or pre["wake_count"] != pre["pulse_count"]
            or pre["sleep_count"] != pre["pulse_count"]
            or not HEX64.fullmatch(pre["last_event_hash"])):
        raise HomeEvidenceError("HOLD_HOME_ACTIONS_FAILURE_IDENTITY", partial)

    source_paths = (
        HOME_RESIDENT_WORKFLOW_PATH,
        "tools/genesis_git_habitat_resident_provider.py",
        "tools/run_genesis_git_habitat_resident_cycle.py",
    )
    source_files = {}
    for path in source_paths:
        try:
            source_files[path] = verify_git_source_file(read, commit, path)
        except HomeEvidenceError as exc:
            raise HomeEvidenceError(exc.status, partial) from exc

    artifact_sha256 = metadata["digest"][7:]
    event_id = (
        f"{HOME_RESIDENT_REPOSITORY}:run:{run_id}:artifact:{artifact_id}:"
        f"cycle:{cycle_id}"
    )
    home = {
        **partial,
        "event_id": event_id,
        "cycle_id": cycle_id,
        "artifact_id": artifact_id,
        "artifact_sha256": artifact_sha256,
        "artifact_size_bytes": metadata["size_in_bytes"],
        "failure": failure,
        "pre_cycle_state": pre,
        "source_files": source_files,
        "artifact_members": {
            name: {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
                "content_base64": base64.b64encode(payload).decode("ascii"),
            }
            for name, payload in members.items()
        },
        "stimulus_id": None,
        "raw_output_retained": False,
    }
    home["target_task"] = target_task(home)
    return home


def verify_eye_r3(path: Path, context: str) -> dict | None:
    if not path.is_file():
        return None
    try:
        obj = strict_json(path.read_bytes())
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if (not verified(obj)
            or obj.get("schema") != "janus.inaihr.source_witness.eye_r3.v1"
            or obj.get("context") != context
            or obj.get("status") != "SOURCE_WITNESS_ONLY__INDEPENDENT_TARGET_EXAM_HOLD"
            or obj.get("training_admitted") is not False
            or obj.get("authority") is not False
            or obj.get("gradient_updates_new") != 0
            or obj.get("gs_delta") != 0):
        return None
    routes = obj.get("routes")
    if not isinstance(routes, list):
        return None
    route = next(
        (row for row in routes
         if isinstance(row, dict)
         and row.get("candidate_id") == "syn:7715ed2c382000f94f90"),
        None,
    )
    if not isinstance(route, dict):
        return None
    source_rows = route.get("sources")
    if not isinstance(source_rows, list) or len(source_rows) != 2:
        return None
    sources = {
        row.get("path"): row
        for row in source_rows
        if isinstance(row, dict)
    }
    expected = {
        "EYE/r3/generated/EYE-R3-RECEIPT.json":
            "c18ddcbe908a9bc72a9e55520868725a8374b087fda9162622a7a71d74fdeb91",
        "EYE/r3/generated/EYE-R3-MACHINE-CATALOG.json":
            "75153600593d400355e2d625bde98286b31df6c79b3727f192d46a222a39b3c3",
    }
    if (route.get("source_registry_commit") != "744bf7f506215d7c9688017c4c57f9e38ef7eaf8"
            or route.get("status") != "SOURCE_BYTES_BOUND__TARGET_EXAM_HOLD"
            or route.get("training_admitted") is not False
            or route.get("independent_target_exam") is not False
            or set(sources) != set(expected)
            or any(sources[name].get("observed_sha256") != digest
                   or sources[name].get("graph_hash_matches_raw") is not True
                   or sources[name].get("status") != "EXACT_SOURCE_BOUND"
                   for name, digest in expected.items())):
        return None
    return {"receipt_sha256": obj["sha256"], "context": context}


def read_inaihr_context(path: Path = INAIHR_CONTEXT) -> str | None:
    try:
        obj = strict_json(path.read_bytes())
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    context = obj.get("context_sha256")
    if (not isinstance(context, str) or not HEX64.fullmatch(context)
            or obj.get("schema") != "janus.semantic_synthesis_context.v1"
            or context != sha256_bytes(canonical_bytes(
                {key: value for key, value in obj.items() if key != "context_sha256"}
            ))
            or not isinstance(obj.get("source"), dict)
            or obj["source"].get("repository") != "Hawkar-usls/iNaiHR"
            or not isinstance(obj.get("capabilities"), dict)
            or obj["capabilities"].get("may_be_direct_gradient_signal") is not False):
        return None
    return context


def verify_agape_policy(path: Path = AGAPE_POLICY_PATH) -> dict | None:
    try:
        obj = strict_json(path.read_bytes())
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    agents = obj.get("agents")
    if (not verified(obj)
            or obj.get("schema") != "janus.population.r7.plan.v1"
            or obj.get("sha256") != AGAPE_POLICY_SHA256
            or not isinstance(agents, dict)
            or set(agents) != {"SCOUT_HRAIN_02", "SCOUT_GENESIS_17"}
            or any(type(v.get("peer_query_budget")) is not int
                   or v["peer_query_budget"] < 0
                   or not isinstance(v.get("registry_operation"), str)
                   for v in agents.values() if isinstance(v, dict))
            or any(not isinstance(v, dict) for v in agents.values())):
        return None
    return {"path": str(path), "sha256": obj["sha256"]}


def observe(
    read=gh_read,
    *,
    eye_root: Path = EYE_R3_ROOT,
    context_path: Path = INAIHR_CONTEXT,
    agape_policy_path: Path = AGAPE_POLICY_PATH,
    receipt_root: Path = RECEIPT_ROOT,
    downloader=download_action_artifact,
) -> dict:
    try:
        resident = observe_resident_failure(
            read, receipt_root=receipt_root, downloader=downloader
        )
    except HomeEvidenceError as exc:
        return hold(exc.status, home=exc.home)

    if resident is not None:
        task = resident.pop("target_task")
        context = read_inaihr_context(context_path)
        result = hold("HOLD_AGENT_OWN_ATTEMPT_REQUIRED", home=resident)
        result["agape"]["fresh_target_task"] = task
        result["agape"]["status"] = "HOLD_AGENT_OWN_ATTEMPT_REQUIRED"
        if context is None:
            result["status"] = "HOLD_INAIHR_CONTEXT"
            return result
        r3 = verify_eye_r3(eye_root / f"{context}.json", context)
        if r3 is None:
            result["status"] = "HOLD_EYE_R3_SOURCE_WITNESS"
            return result
        result["eye_r3"] = r3
        policy = verify_agape_policy(agape_policy_path)
        if policy is None:
            result["status"] = "HOLD_AGAPE_POLICY_BIND"
            return result
        result["agape"]["policy"] = policy
        result["nimb"]["status"] = "HOLD_NO_AGENT_DEMAND"
        result["nimb"]["demand_binding_required"] = {
            "source_event_id": resident["event_id"],
            "target_task_id": task["task_id"],
            "consumer_receipt_required": True,
        }
        return result

    branch_ref = quote(HOME_BRANCH, safe="")
    branch = read(f"repos/{HOME_REPOSITORY}/branches/{branch_ref}")
    commit = branch.get("commit") if isinstance(branch, dict) else None
    head = commit.get("sha") if isinstance(commit, dict) else None
    if not isinstance(head, str) or not HEX40.fullmatch(head):
        return hold("HOLD_HOME_SOURCE_UNAVAILABLE")
    if head == HOME_BASE_COMMIT:
        return hold("HOLD_NO_FRESH_HOME_STIMULUS", home_head=head)

    compare = read(
        f"repos/{HOME_REPOSITORY}/compare/{HOME_BASE_COMMIT}...{head}"
    )
    if (not isinstance(compare, dict)
            or compare.get("status") != "ahead"
            or type(compare.get("behind_by")) is not int
            or compare["behind_by"] != 0
            or type(compare.get("ahead_by")) is not int
            or not 0 < compare["ahead_by"] <= 8
            or not isinstance(compare.get("files"), list)
            or type(compare.get("changed_files")) is not int
            or compare["changed_files"] != len(compare["files"])
            or compare["changed_files"] > 300):
        return hold("HOLD_HOME_LINEAGE_OR_DIFF")
    if any(not isinstance(row, dict) or not isinstance(row.get("filename"), str)
           or not isinstance(row.get("status"), str) for row in compare["files"]):
        return hold("HOLD_HOME_LINEAGE_OR_DIFF")

    cycle_changes = [
        row for row in compare["files"]
        if isinstance(row, dict)
        and isinstance(row.get("filename"), str)
        and row["filename"].startswith(CYCLE_PREFIX)
        and row["filename"].endswith(".json")
    ]
    if any(row.get("status") != "added" for row in cycle_changes):
        return hold("HOLD_HOME_CYCLE_MUTATION", home_head=head)
    candidates = [
        row["filename"] for row in cycle_changes
        if CYCLE_PATH.fullmatch(row["filename"])
    ]
    if not candidates:
        return hold("HOLD_NO_FRESH_HOME_STIMULUS", home_head=head)
    if len(candidates) != 1:
        return hold("HOLD_AMBIGUOUS_FRESH_HOME_STIMULI", home_head=head)
    try:
        source = verify_cycle(read, head, candidates[0])
    except (ValueError, TypeError, KeyError, UnicodeError, OSError):
        return hold("HOLD_HOME_CYCLE_VERIFICATION", home_head=head)

    context = read_inaihr_context(context_path)
    if context is None:
        return hold("HOLD_INAIHR_CONTEXT", home=source)
    r3 = verify_eye_r3(eye_root / f"{context}.json", context)
    if r3 is None:
        return hold("HOLD_EYE_R3_SOURCE_WITNESS", home=source)
    policy = verify_agape_policy(agape_policy_path)
    if policy is None:
        return hold("HOLD_AGAPE_POLICY_BIND", home=source, eye_r3=r3)

    result = hold("HOLD_AGAPE_FRESH_TARGET_TASK_REQUIRED", home=source)
    result["eye_r3"] = r3
    result["agape"]["policy"] = policy
    result["agape"]["status"] = "HOLD_NO_FRESH_TARGET_TASK_OR_AGENT_DEMAND"
    result["nimb"]["status"] = "HOLD_NO_AGENT_DEMAND"
    result["nimb"]["demand_binding_required"] = {
        "stimulus_id": source["stimulus_id"],
        "home_cycle_receipt_hash": source["cycle_receipt_hash"],
        "consumer_receipt_required": True,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if (os.environ.get("GITHUB_REPOSITORY") != "Hawkar-usls/Janus-Demiurge"
            or os.environ.get("GITHUB_REF") != "refs/heads/main"):
        raise ValueError("SCOPE")
    run = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    destination = Path(args.out) if args.out else Path(
        "demiurge/conductor/state/HOME_AGAPE_NIMB_R1"
    ) / f"{run}-{attempt}.json"
    if destination.exists():
        old = strict_json(destination.read_bytes())
        if not verified(old):
            raise ValueError("EXISTING_RECEIPT_INVALID")
        print("HOME_AGAPE_NIMB_R1 existing receipt", old["status"], flush=True)
        return
    result = seal({
        "schema": "janus.home.agape.nimb.binding.r1",
        "run": run,
        "attempt": attempt,
        **observe(),
    })
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print("HOME_AGAPE_NIMB_R1", result["status"], flush=True)


if __name__ == "__main__":
    main()
