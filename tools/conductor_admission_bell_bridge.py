"""Fail-closed bridge from independent admission to the existing BELL executor.

An admission file is only a request, never a grant. Live queue planning and
exact entry comparison are mandatory. No child dispatch by default.
"""
import argparse
import hashlib
import json
import os
import pathlib
from tools.conductor_cross_repo_queue import plan
from tools.conductor_bell_cross_repo import execute_one


def bridge(admission, *, authorized=False, read=None):
    result = {"schema": "janus.conductor.admission_bell_bridge.v1",
              "status": "HOLD_ADMISSION", "run_id": None, "authority_delta": 0}
    if not isinstance(admission, dict) or admission.get("schema") != "janus.conductor.organ_admission.v1":
        return result
    entries = admission.get("entries")
    if not isinstance(entries, list) or len(entries) != 1:
        return result
    evidence = entries[0]
    if not isinstance(evidence, dict) or evidence.get("decision") != "PASS" or evidence.get("exam") != "PASS":
        return result
    required = ("repo", "workflow", "organ_evidence_sha256")
    if not all(isinstance(evidence.get(k), str) for k in required):
        return result
    # A self-declared PASS is not an independent attestation. Require the
    # trusted, separately provisioned exact digest of the admission bytes.
    expected = os.environ.get("JANUS_ADMISSION_SHA256", "")
    canonical = json.dumps(admission, sort_keys=True, separators=(",", ":")).encode()
    if len(expected) != 64 or hashlib.sha256(canonical).hexdigest() != expected:
        result["status"] = "HOLD_UNATTESTED_ADMISSION"
        return result
    stop = os.environ.get("JANUS_STOP", "").lower() not in ("", "0", "false")
    if stop:
        result["status"] = "HOLD_JANUS_STOP"
        return result
    try:
        queue = plan([{k: evidence[k] for k in required}], read=read, stop=stop) if read else plan([{k: evidence[k] for k in required}], stop=stop)
        entry = queue["entries"][0]
        result["queue_sha256"] = queue["sha256"]
        if entry.get("reason") != "BELL_CLAIM_AND_CUSTODY_REQUIRED":
            result["status"] = "HOLD_QUEUE_" + entry.get("reason", "UNKNOWN")
            return result
        if not authorized:
            result["status"] = "HOLD_NOT_AUTHORIZED"
            return result
        return execute_one(entry, authorized=True, read=read) if read else execute_one(entry, authorized=True)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        result["status"] = "HOLD_BRIDGE_PREFLIGHT_UNKNOWN"
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--admission", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    try:
        result = bridge(json.loads(args.admission.read_text()), authorized=args.execute)
    except (ValueError, OSError):
        result = {"schema": "janus.conductor.admission_bell_bridge.v1", "status": "HOLD_ADMISSION_UNREADABLE", "run_id": None, "authority_delta": 0}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
