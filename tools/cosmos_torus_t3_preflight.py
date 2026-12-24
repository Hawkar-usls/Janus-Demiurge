#!/usr/bin/env python3
"""Read-only COSMOS T3 preflight. Never presents an infrastructure check as cosmology evidence."""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

AGENT = Path("scout_swarm/state/agents/SCOUT_COSMOS_04.json")
PROTOCOL = Path("research/cosmos/torus_t3_1346_preregistration.json")

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runtime/cosmos/torus_t3_preflight_receipt.json")
    args = parser.parse_args()
    agent = json.loads(AGENT.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    assert agent["agent_id"] == "SCOUT_COSMOS_04"
    assert protocol["issue"] == 1346
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    receipt = {
        "schema": "janus.cosmos.torus_t3.preflight_receipt.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "agent_id": agent["agent_id"],
        "agent_status": agent.get("status"),
        "agent_file_sha256": sha256(AGENT),
        "protocol_sha256": sha256(PROTOCOL),
        "historical_agent_file_modified": False,
        "hypothesis_test_executed": False,
        "observational_data_sha256": [],
        "science_verdict": "INCONCLUSIVE_NO_CMB_DATA",
        "gate": "HOLD_REAL_OBSERVATIONS_REQUIRED",
        "note": "Read-only agent and protocol integrity preflight, NOT a scientific experiment."
    }
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
