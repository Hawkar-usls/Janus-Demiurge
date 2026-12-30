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
