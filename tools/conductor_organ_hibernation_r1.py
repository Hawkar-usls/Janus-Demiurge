"""GitHub-native organ lifecycle reducer. No dispatch, training or privilege escalation."""
from __future__ import annotations
import hashlib
import json

SCHEMA = "janus.github_native.organ_state.v1"
STATES = frozenset({"HIBERNATING", "WAKING", "ACTIVE", "CHECKPOINTING", "RECOVERING"})
TRANSITIONS = {
    "HIBERNATING": {"WAKE": "WAKING"},
    "WAKING": {"START": "ACTIVE", "FAIL": "RECOVERING"},
    "ACTIVE": {"CHECKPOINT": "CHECKPOINTING", "FAIL": "RECOVERING"},
    "CHECKPOINTING": {"SLEEP": "HIBERNATING", "FAIL": "RECOVERING"},
    "RECOVERING": {"RESUME": "WAKING", "SLEEP": "HIBERNATING"},
}

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

def initial(organ):
    if not isinstance(organ, str) or not organ or len(organ) > 80:
        raise ValueError("ORGAN_INVALID")
    return {"schema": SCHEMA, "organ": organ, "state": "HIBERNATING", "generation": 0,
            "last_event_id": None, "checkpoint_sha256": None, "authority_delta": 0}

def transition(state, event, event_id, *, checkpoint_sha256=None, expected_generation=None):
    if state.get("schema") != SCHEMA or state.get("state") not in STATES or state.get("authority_delta") != 0:
        raise ValueError("STATE_INVALID")
    if type(state.get("generation")) is not int or state["generation"] < 0:
        raise ValueError("GENERATION_INVALID")
    if not isinstance(event_id, str) or not event_id or len(event_id) > 128:
        raise ValueError("EVENT_ID_INVALID")
    if expected_generation is not None and expected_generation != state["generation"]:
        raise ValueError("STALE_GENERATION_HOLD")
    if state["last_event_id"] == event_id:
        return dict(state)
    target = TRANSITIONS.get(state["state"], {}).get(event)
    if target is None:
        raise ValueError("TRANSITION_DENIED")
    if event == "SLEEP" and state["state"] == "CHECKPOINTING":
        if not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64 or any(c not in "0123456789abcdef" for c in checkpoint_sha256):
            raise ValueError("CHECKPOINT_SHA_HOLD")
    result = dict(state)
    result.update(state=target, generation=state["generation"] + 1, last_event_id=event_id)
    if event == "SLEEP" and state["state"] == "CHECKPOINTING":
        result["checkpoint_sha256"] = checkpoint_sha256
    return result

def recovery_decision(state, *, latest_run_status, latest_run_conclusion):
    """Advisory only: never elects a leader or dispatches a workflow."""
    if state.get("schema") != SCHEMA or state.get("authority_delta") != 0:
        return "HOLD_INVALID_STATE"
    if latest_run_status != "completed":
        return "HOLD_RUN_NOT_TERMINAL"
    if latest_run_conclusion == "success":
        return "NO_RECOVERY_REQUIRED"
    return "RECOVERY_PROPOSAL_ONLY"


# A cycle checkpoint records the existing Conductor's observations, not a
# model checkpoint, lease, or permission to launch/replay a workflow.
CYCLE_SCHEMA = "janus.ocean.conductor_lifecycle_checkpoint.r1"
REPOSITORY = "Hawkar-usls/Janus-Demiurge"

def cycle_checkpoint(receipt):
    import re
    if (receipt.get("schema") != "janus.demiurge.conductor_receipt.v1"
            or receipt.get("repository") != REPOSITORY
            or receipt.get("authority_delta") != 0
            or not re.fullmatch(r"demiurge-[0-9]{8}T[0-9]{6}Z-[a-f0-9]{8}", str(receipt.get("cycle_id")))
            or not re.fullmatch(r"[a-f0-9]{40}", str(receipt.get("source_sha")))):
        raise ValueError("CONDUCTOR_LIFECYCLE_SOURCE_HOLD")
    rows = receipt.get("child_runs")
    if not isinstance(rows, list) or len(rows) > 5 or receipt.get("dispatch_count") != len(rows):
        raise ValueError("CONDUCTOR_LIFECYCLE_BUDGET_HOLD")
    organs = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("CONDUCTOR_LIFECYCLE_ROW_HOLD")
        name = row.get("workflow")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,75}\.ya?ml", name) or name in seen:
            raise ValueError("CONDUCTOR_LIFECYCLE_IDENTITY_HOLD")
        seen.add(name)
        rid = row.get("run_id")
        head = row.get("child_head_sha")
        exact = type(rid) is int and rid > 0 and isinstance(head, str) and bool(re.fullmatch(r"[a-f0-9]{40}", head))
        if not exact:
            rid, head = None, None
        terminal = row.get("terminal") is True and exact
        conclusion = row.get("conclusion") if terminal else None
        if conclusion not in ("success", "failure", "cancelled", "timed_out", "skipped",
                              "neutral", "action_required", "stale", "startup_failure"):
            conclusion = None
        identity = {"workflow": name, "run_id": rid, "head_sha": head,
                    "terminal": terminal, "conclusion": conclusion}
        organs.append(project_organ(identity))
    source = {k:v for k,v in receipt.items() if k != "github_native_r1"}
    checkpoint = {"schema": CYCLE_SCHEMA, "repository": REPOSITORY,
                  "cycle_id": receipt["cycle_id"], "source_commit": receipt["source_sha"],
                  "source_receipt_sha256": digest(source), "organs": organs,
                  "status": "OBSERVATION_ONLY_ADMISSION_HOLD",
                  "checkpoint_kind": "CONDUCTOR_TERMINAL_METADATA_ONLY",
                  "training_admitted": False, "authority_delta": 0, "auto_replay": False}
    checkpoint["checkpoint_sha256"] = digest(checkpoint)
    return checkpoint

def project_organ(identity):
    """Logical lifecycle of a recorded work item; not physical organ uptime."""
    state = transition(initial(identity["workflow"]), "WAKE", "wake", expected_generation=0)
    if identity["run_id"] is not None:
        state = transition(state, "START", "start", expected_generation=1)
    if identity["terminal"] and identity["conclusion"] == "success":
        state = transition(state, "CHECKPOINT", "checkpoint", expected_generation=2)
        state = transition(state, "SLEEP", "sleep", expected_generation=3,
                           checkpoint_sha256=digest(identity))
        disposition = "TERMINAL_METADATA_HIBERNATING"
    elif identity["terminal"]:
        state = transition(state, "FAIL", "fail", expected_generation=state["generation"])
        disposition = "RECOVERY_HOLD_NO_REPLAY"
    else:
        disposition = "UNRESOLVED_HOLD_NO_REPLAY"
    return {"identity": identity, "lifecycle": state, "disposition": disposition}

def verify_cycle_checkpoint(obj):
    import re
    fields = {"schema","repository","cycle_id","source_commit","source_receipt_sha256",
              "organs","status","checkpoint_kind","training_admitted","authority_delta",
              "auto_replay","checkpoint_sha256"}
    if (not isinstance(obj, dict) or set(obj) != fields or obj.get("schema") != CYCLE_SCHEMA
            or obj.get("repository") != REPOSITORY or obj.get("authority_delta") != 0
            or obj.get("training_admitted") is not False or obj.get("auto_replay") is not False
            or obj.get("status") != "OBSERVATION_ONLY_ADMISSION_HOLD"
            or obj.get("checkpoint_kind") != "CONDUCTOR_TERMINAL_METADATA_ONLY"
            or not re.fullmatch(r"[a-f0-9]{40}", str(obj.get("source_commit")))
            or not re.fullmatch(r"demiurge-[0-9]{8}T[0-9]{6}Z-[a-f0-9]{8}", str(obj.get("cycle_id")))
            or not re.fullmatch(r"[a-f0-9]{64}", str(obj.get("source_receipt_sha256")))
            or obj["checkpoint_sha256"] != digest({k:v for k,v in obj.items() if k!="checkpoint_sha256"})
            or not isinstance(obj.get("organs"), list) or len(obj["organs"]) > 5):
        raise ValueError("LIFECYCLE_CHECKPOINT_HOLD")
    seen = set()
    for row in obj["organs"]:
        if not isinstance(row,dict) or set(row) != {"identity","lifecycle","disposition"}:
            raise ValueError("LIFECYCLE_ROW_HOLD")
        i=row["identity"]
        if (not isinstance(i,dict) or set(i) != {"workflow","run_id","head_sha","terminal","conclusion"}
                or not isinstance(i["workflow"],str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]{1,75}\.ya?ml", i["workflow"])
                or i["workflow"] in seen or type(i["terminal"]) is not bool
                or (i["run_id"] is None) != (i["head_sha"] is None)
                or (i["run_id"] is not None and (type(i["run_id"]) is not int or i["run_id"]<=0
                    or not re.fullmatch(r"[a-f0-9]{40}",str(i["head_sha"]))))
                or (i["terminal"] and i["run_id"] is None)
                or (not i["terminal"] and i["conclusion"] is not None)
                or i["conclusion"] not in (None,"success","failure","cancelled","timed_out","skipped",
                                           "neutral","action_required","stale","startup_failure")
                or project_organ(i) != row):
            raise ValueError("LIFECYCLE_PROJECT_MISMATCH")
        seen.add(i["workflow"])
    return obj

def ocean_handoff(checkpoint):
    """Use the existing Ocean confluence and R3 return, not another queue."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from tools.janus_ocean_existing_receipt_confluence_r1 import collect
    from experiments.ocean_transformer.ocean_r3_registry_bridge import consume_ocean_confluence_witness
    verify_cycle_checkpoint(checkpoint)
    with TemporaryDirectory() as temp:
        p=Path(temp)/"checkpoint.json"
        p.write_text(json.dumps(checkpoint,sort_keys=True,separators=(",",":"),ensure_ascii=False)+"\n",encoding="utf-8")
        witness=collect([("conductor_lifecycle",p)])
        return consume_ocean_confluence_witness(witness,checkpoint)

def restore_cycle_checkpoint(receipt, expected_receipt_sha256):
    """Exact readback of a committed receipt, with no dispatch or replay."""
    if digest(receipt)!=expected_receipt_sha256:
        raise ValueError("CONDUCTOR_COMMITTED_RECEIPT_SHA_HOLD")
    checkpoint=cycle_checkpoint(receipt)
    extension=receipt.get("github_native_r1")
    if extension is not None and extension != {"checkpoint":checkpoint,"ocean":ocean_handoff(checkpoint)}:
        raise ValueError("CONDUCTOR_PERSISTED_LIFECYCLE_DRIFT")
    return checkpoint
