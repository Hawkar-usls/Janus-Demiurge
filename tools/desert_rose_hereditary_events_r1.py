"""Desert Rose hereditary event chain: immutable evidence pointers, not gradients.

Append-only chain can be resumed from a previously authenticated artifact.
Never ingest sealed exam content, secrets, raw samples or private repositories.
"""
import hashlib
import json
import re

SHA40 = re.compile(r"^[a-f0-9]{40}$")
SHA64 = re.compile(r"^[a-f0-9]{64}$")
SOURCE = re.compile(r"^[A-Za-z0-9_./:#-]{1,200}$")
KINDS = {"observation", "experiment", "training", "survive", "maat", "generation", "rollback", "repair"}
STATUSES = {"PASS", "FAIL", "HOLD", "UNKNOWN", "INVALID", "INCONCLUSIVE", "NO_BENEFIT"}
REPOS = {"Hawkar-usls/Janus-Demiurge", "Hawkar-usls/Janus-Fundamentum", "Hawkar-usls/janus-meta-registry"}
MAX = 500

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()

def validate_event(e):
    fields = {"event_id", "kind", "repository", "source", "source_sha256", "status", "generation", "parent_generation"}
    if not isinstance(e, dict) or set(e) != fields:
        raise ValueError("EVENT_SCHEMA")
    if not isinstance(e["event_id"], str) or not SOURCE.fullmatch(e["event_id"]):
        raise ValueError("EVENT_ID")
    if e["kind"] not in KINDS or e["repository"] not in REPOS or not SOURCE.fullmatch(str(e["source"])):
        raise ValueError("EVENT_SOURCE")
    if not isinstance(e["source_sha256"], str) or not SHA64.fullmatch(e["source_sha256"]):
        raise ValueError("EVENT_DIGEST")
    if e["status"] not in STATUSES:
        raise ValueError("EVENT_STATUS")
    if type(e["generation"]) is not int or type(e["parent_generation"]) is not int or not (0 < e["parent_generation"] <= e["generation"] <= 1000000):
        raise ValueError("GENERATION_RELATION")
    return e

def extend(previous, events, main_sha):
    if not isinstance(main_sha, str) or not SHA40.fullmatch(main_sha):
        raise ValueError("MAIN_SHA")
    if previous is not None:
        if not isinstance(previous, dict) or previous.get("schema") != "janus.desert_rose.hereditary_events.v1":
            raise ValueError("PREVIOUS_SCHEMA")
        if previous.get("chain_sha256") != digest({k:v for k,v in previous.items() if k != "chain_sha256"}):
            raise ValueError("PREVIOUS_CHAIN_TAMPERED")
        if previous.get("authority_delta") != 0 or previous.get("training_admission") is not False:
            raise ValueError("PREVIOUS_AUTHORITY")
    if not isinstance(events, list) or len(events) > MAX:
        raise ValueError("EVENT_BUDGET")
    old = previous.get("events", []) if previous else []
    if not isinstance(old, list) or len(old)+len(events) > MAX:
        raise ValueError("CHAIN_BUDGET")
    for e in old:
        validate_event(e)
    new = [validate_event(e) for e in events]
    ids = [e["event_id"] for e in old+new]
    if len(ids) != len(set(ids)):
        raise ValueError("DUPLICATE_EVENT")
    out = {"schema":"janus.desert_rose.hereditary_events.v1",
           "previous_chain_sha256":previous["chain_sha256"] if previous else None,
           "main_sha":main_sha,
           "events":old+new,
           "authority_delta":0,"training_admission":False,
           "gradient_updates":0,"external_ai_calls":0,
           "exam_payloads_included":False,
           "publication":"REVIEW_ONLY",
           "next_step":"INDEPENDENT_SOURCE_ADMISSION_THEN_SURVIVE_MAAT"}
    out["chain_sha256"] = digest(out)
    return out
