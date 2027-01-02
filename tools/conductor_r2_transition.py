"""CONDUCTOR R2 fail-closed transition contract; no dispatch or promotion authority."""
import hashlib
import json
import re

STATES = ("WAKE", "EXECUTE", "INDEPENDENT_EXAM", "HOLD", "REPAIR", "RE_EXAM", "PASS", "REGISTRY", "HIBERNATE")
EDGES = {
    "WAKE": {"EXECUTE", "HOLD"},
    "EXECUTE": {"INDEPENDENT_EXAM", "HOLD"},
    "INDEPENDENT_EXAM": {"PASS", "HOLD"},
    "HOLD": {"REPAIR", "REGISTRY"},
    "REPAIR": {"RE_EXAM", "HOLD"},
    "RE_EXAM": {"PASS", "HOLD"},
    "PASS": {"REGISTRY"},
    "REGISTRY": {"HIBERNATE"},
    "HIBERNATE": set(),
}
HEX40 = re.compile(r"[0-9a-f]{40}\\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\\Z")
MAX_REPAIRS = 2


def seal(record):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def begin(event_id, organ, head_sha, predecessor_sha256):
    if not all(isinstance(x, str) and x and len(x) <= 160 for x in (event_id, organ)):
        raise ValueError("IDENTITY")
    if not HEX40.fullmatch(head_sha) or not HEX64.fullmatch(predecessor_sha256):
        raise ValueError("PROVENANCE")
    claim = seal({"event_id": event_id, "organ": organ, "head_sha": head_sha,
                  "predecessor_sha256": predecessor_sha256})
    return {"schema": "janus.conductor.r2.transition.v1", "state": "WAKE",
            "claim": claim, "head_sha": head_sha, "repairs": 0, "history": ["WAKE"],
            "exam_receipt_sha256": None, "authority": False}


def advance(record, target, *, exam=None, repair_evidence=None):
    if record["state"] not in EDGES or target not in EDGES[record["state"]]:
        raise ValueError("ILLEGAL_TRANSITION")
    if record["state"] == "HOLD" and target == "REPAIR":
        if record["repairs"] >= MAX_REPAIRS or not isinstance(repair_evidence, str) or not HEX64.fullmatch(repair_evidence):
            raise ValueError("REPAIR_NOT_ADMITTED")
    if target == "PASS":
        if not isinstance(exam, dict) or exam.get("independent") is not True or exam.get("survive") != "PASS" or exam.get("maat") != "PASS" or exam.get("head_sha") != record["head_sha"] or not isinstance(exam.get("sha256"), str) or not HEX64.fullmatch(exam["sha256"]):
            raise ValueError("EXAM_NOT_ATTESTED")
    if target == "HIBERNATE" and record["history"][-1] != "REGISTRY":
        raise ValueError("REGISTRY_REQUIRED")
    result = {**record, "state": target, "history": [*record["history"], target]}
    if target == "REPAIR":
        result["repairs"] += 1
    if target == "PASS":
        result["exam_receipt_sha256"] = exam["sha256"]
    return result
