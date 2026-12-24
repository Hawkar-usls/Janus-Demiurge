"""DESERT ROSE R1.3: bounded, public, evidence-only context handoff.

This does not fetch secrets, dispatch workflows, admit training data, or promote models.
Inputs must be explicit JSON evidence records from approved observers.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

SCHEMA = "janus.desert_rose.context_spine.r13.v1"
SHA = re.compile(r"^[a-f0-9]{40}$")
HEX64 = re.compile(r"^[a-f0-9]{64}$")
SAFE = re.compile(r"^[A-Za-z0-9_.:/#-]{1,200}$")
MAX_RECORDS = 200
MAX_BYTES = 1024 * 1024
ALLOWED_KINDS = {"commit", "workflow_run", "artifact", "pull_request", "candidate", "exam", "observation", "context_manifest"}
ALLOWED_STATUSES = {"PASS", "FAIL", "HOLD", "UNKNOWN", "INVALID", "INCONCLUSIVE", "PENDING"}
ALLOWED_REPOS = {"Hawkar-usls/Janus-Demiurge", "Hawkar-usls/Janus-Fundamentum", "Hawkar-usls/janus-meta-registry"}
FORBIDDEN_KEYS = {"token", "secret", "password", "authorization", "cookie", "private_key", "access_token", "email", "prompt", "payload", "raw_data"}

def seal(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()

def validate_record(item):
    if not isinstance(item, dict) or set(item) != {"kind", "repository", "source", "source_sha", "status", "summary"}:
        raise ValueError("INVALID_RECORD_SCHEMA")
    if item["kind"] not in ALLOWED_KINDS or item["repository"] not in ALLOWED_REPOS:
        raise ValueError("UNAPPROVED_SOURCE")
    if not isinstance(item["source"], str) or not SAFE.fullmatch(item["source"]):
        raise ValueError("UNSAFE_SOURCE_IDENTIFIER")
    if not isinstance(item["source_sha"], str) or not (SHA.fullmatch(item["source_sha"]) or HEX64.fullmatch(item["source_sha"])):
        raise ValueError("INVALID_SOURCE_SHA")
    if item["status"] not in ALLOWED_STATUSES:
        raise ValueError("INVALID_STATUS")
    if not isinstance(item["summary"], str) or len(item["summary"]) > 300:
        raise ValueError("INVALID_SUMMARY")
    lowered = item["summary"].lower()
    if any(term in lowered for term in ("ghp_", "github_pat_", "-----begin", "bearer ", "sk-")):
        raise ValueError("POSSIBLE_SECRET")
    return item

def build(input_data):
    if not isinstance(input_data, dict) or set(input_data) != {"main_sha", "records", "context_manifest_sha", "generation"}:
        raise ValueError("INVALID_INPUT_SCHEMA")
    if not SHA.fullmatch(str(input_data["main_sha"])) or not SHA.fullmatch(str(input_data["context_manifest_sha"])):
        raise ValueError("INVALID_LINEAGE")
    if input_data["generation"] != 66:
        raise ValueError("UNVERIFIED_GENERATION")
    records = input_data["records"]
    if not isinstance(records, list) or len(records) > MAX_RECORDS:
        raise ValueError("RECORD_BUDGET")
    validated = [validate_record(r) for r in records]
    keys = [(r["repository"], r["kind"], r["source"], r["source_sha"]) for r in validated]
    if len(keys) != len(set(keys)):
        raise ValueError("DUPLICATE_EVIDENCE")
    validated.sort(key=lambda r: (r["repository"], r["kind"], r["source"]))
    out = {
        "schema": SCHEMA,
        "main_sha": input_data["main_sha"],
        "context_manifest_sha": input_data["context_manifest_sha"],
        "generation": 66,
        "candidate_generation": 67,
        "champion_status": "CHAMPION",
        "candidate_status": "HOLD",
        "records": validated,
        "nearest_missing_link": "VERIFY_EXISTING_G67_CANDIDATE_IDENTITY_THEN_INDEPENDENT_MAAT",
        "context_mechanisms": ["STATUS_FIRST", "CAPTAIN_OBVIOUS", "JANUS_FRONT_BACK", "CONTEXT_MANIFEST", "PREEXISTING_SUCCESSOR_FOUND"],
        "export_class": "PUBLIC_METADATA_ONLY",
        "external_agent_handoff": "USER_MEDIATED_OR_SEPARATELY_AUTHORIZED",
        "training_proposal": {"status": "REQUIRES_INDEPENDENT_SOURCE_ADMISSION", "observations": 0, "gradient_updates": 0},
        "training_admission": False,
        "production_authority": False,
        "authority_delta": 0,
        "write_count": 0,
        "external_ai_calls": 0
    }
    out["sha256"] = seal(out)
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    path = Path(args.input)
    if path.stat().st_size > MAX_BYTES:
        raise SystemExit("INPUT_TOO_LARGE")
    obj = json.loads(path.read_text())
    if any(k.lower() in FORBIDDEN_KEYS for k in obj):
        raise SystemExit("FORBIDDEN_INPUT_FIELD")
    result = build(obj)
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("DESERT_ROSE_CONTEXT_SPINE=" + result["sha256"])

if __name__ == "__main__":
    main()
