"""BELL R1.2: source-bound peer witness, no recovery authority."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path
from tools.conductor_bell_r1 import audit
from tools.conductor_organism_observation import gh_read, SHA

ROOT = "Hawkar-usls/Janus-Demiurge"
STATE = "demiurge/conductor/state/JANUS_CONDUCTOR_STATE.json"
PHASES = ("SENSE", "THINK", "VERIFY", "REMEMBER")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
CYCLE = re.compile(r"^demiurge-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$")

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")).hexdigest()

def verify_cycle(state, receipt, read=gh_read):
    """Readback proves exact workflow history, not general organ liveness."""
    if not isinstance(state, dict) or not isinstance(receipt, dict):
        raise ValueError("BELL_RECEIPT_UNKNOWN")
    if state.get("schema") != "janus.demiurge.conductor_state.v1" or receipt.get("schema") != "janus.demiurge.conductor_receipt.v1":
        raise ValueError("BELL_SCHEMA")
    if not CYCLE.fullmatch(str(state.get("last_cycle_id"))) or state["last_cycle_id"] != receipt.get("cycle_id"):
        raise ValueError("BELL_CYCLE_MISMATCH")
    if state.get("last_receipt_sha256") != digest(receipt):
        raise ValueError("BELL_RECEIPT_HASH")
    if receipt.get("repository") != ROOT or receipt.get("source_sha") != state.get("last_source_sha"):
        raise ValueError("BELL_SOURCE_MISMATCH")
    if receipt.get("authority_delta") != 0 or state.get("authority_delta") != 0:
        raise ValueError("BELL_AUTHORITY")
    if receipt.get("final_phase") != "COMPLETE" or state.get("last_final_phase") != "COMPLETE":
        raise ValueError("BELL_NOT_COMPLETE")
    if receipt.get("terminal_reason") != "JANUS_SELECTED_COMPLETE" or state.get("last_terminal_reason") != "JANUS_SELECTED_COMPLETE":
        raise ValueError("BELL_TERMINAL_REASON")
    if not SHA.fullmatch(str(receipt.get("source_sha"))) or not HEX64.fullmatch(str(receipt.get("native_checkpoint_sha256"))):
        raise ValueError("BELL_CHECKPOINT_REFERENCE")
    rows = receipt.get("child_runs")
    if not isinstance(rows, list) or len(rows) != 4 or receipt.get("dispatch_count") != 4 or state.get("last_dispatch_count") != 4:
        raise ValueError("BELL_PHASE_COUNT")
    if tuple(x.get("phase") for x in rows) != PHASES:
        raise ValueError("BELL_PHASE_ORDER")
    if rows[1].get("sense_run_id") != rows[0].get("run_id") or rows[1].get("status") != "CAUSAL_HANDOFF_VERIFIED":
        raise ValueError("BELL_HANDOFF_MISMATCH")
    ids = [x.get("run_id") for x in rows]
    if any(type(i) is not int or i <= 0 for i in ids) or len(set(ids)) != 4 or ids != sorted(ids):
        raise ValueError("BELL_RUN_IDENTITIES")
    allowed = ("janus-research-spine.yml","janus-native-model.yml","janus-rex-lifecycle.yml","janus-outcome-learning.yml")
    for row, workflow in zip(rows, allowed):
        if row.get("workflow") != workflow or row.get("conclusion") != "success" or row.get("terminal") is not True:
            raise ValueError("BELL_CHILD_RECEIPT")
        live = read(f"repos/{ROOT}/actions/runs/{row['run_id']}")
        if not isinstance(live, dict) or live.get("id") != row["run_id"] or live.get("path") != ".github/workflows/" + workflow or live.get("head_branch") != "main" or live.get("head_sha") != row.get("child_head_sha") or live.get("event") != "workflow_dispatch" or live.get("status") != "completed" or live.get("conclusion") != "success" or (live.get("head_repository") or {}).get("full_name") != ROOT:
            raise ValueError("BELL_CHILD_READBACK")
    return {"status":"VERIFIED_COMPLETED_CYCLE", "cycle_id":state["last_cycle_id"],
            "receipt_sha256":state["last_receipt_sha256"], "checkpoint_reference":receipt["native_checkpoint_sha256"],
            "child_run_ids":ids, "authority_delta":0, "organ_liveness":"UNKNOWN"}

def observe_cycle(state, receipt, read=gh_read):
    if state.get("last_final_phase") == "COMPLETE":
        return verify_cycle(state, receipt, read)
    if (state.get("schema") != "janus.demiurge.conductor_state.v1"
        or receipt.get("schema") != "janus.demiurge.conductor_receipt.v1"
        or state.get("last_cycle_id") != receipt.get("cycle_id")
        or state.get("last_receipt_sha256") != digest(receipt)
        or state.get("last_source_sha") != receipt.get("source_sha")
        or receipt.get("repository") != ROOT
        or state.get("authority_delta") != 0 or receipt.get("authority_delta") != 0
        or state.get("last_terminal_reason") != receipt.get("terminal_reason")
        or state.get("last_final_phase") != receipt.get("final_phase")):
        raise ValueError("BELL_STOP_RECEIPT_INVALID")
    rows = receipt.get("child_runs", [])
    if not rows or receipt.get("terminal_reason") != "STARTUP_CHILD_NON_SUCCESS__STOP_FAIL_CLOSED":
        return {"status":"HOLD_UNCLASSIFIED_STOP","cycle_id":state["last_cycle_id"],"organ_liveness":"UNKNOWN","authority_delta":0}
    row = rows[-1]
    rid = row.get("run_id")
    if type(rid) is not int or rid <= 0 or row.get("conclusion") not in {"failure","timed_out"}:
        return {"status":"HOLD_UNCLASSIFIED_STOP","cycle_id":state["last_cycle_id"],"organ_liveness":"UNKNOWN","authority_delta":0}
    live=read(f"repos/{ROOT}/actions/runs/{rid}")
    if (not isinstance(live,dict) or live.get("id") != rid
        or live.get("path") != ".github/workflows/"+str(row.get("workflow"))
        or live.get("head_branch") != "main" or live.get("head_sha") != row.get("child_head_sha")
        or live.get("status") != "completed" or live.get("conclusion") != row["conclusion"]
        or (live.get("head_repository") or {}).get("full_name") != ROOT):
        raise ValueError("BELL_FAILED_CHILD_READBACK")
    return {"status":"VERIFIED_CHILD_FAILURE","cycle_id":state["last_cycle_id"],
            "failed_run_id":rid,"failed_workflow":row["workflow"],"terminal_reason":receipt["terminal_reason"],
            "receipt_sha256":state["last_receipt_sha256"],"organ_liveness":"UNKNOWN","authority_delta":0}

def witness(state, receipt, topology, read=gh_read):
    root = [k for k,v in topology.items() if v.get("repository","").lower() == ROOT.lower()]
    if len(root) != 1:
        raise ValueError("BELL_ROOT_BINDING")
    target = root[0]
    node = topology[target]
    watchers = node.get("watched_by", [])
    if len(watchers) != 2 or len(set(watchers)) != 2 or target in watchers:
        raise ValueError("BELL_WITNESS_TOPOLOGY")
    evidence = observe_cycle(state, receipt, read)
    return {"schema":"janus.conductor.bell.r12.peer_witness", "target":target,
            "designated_primary":watchers[0], "designated_backup":watchers[1],
            "evidence":evidence, "signal":("COMPLETED_CYCLE_OBSERVED" if evidence["status"]=="VERIFIED_COMPLETED_CYCLE" else "STOP_OBSERVED_REVIEW_REQUIRED"),
            "peer_acknowledgments":0, "wake_authorized":False, "dispatch_count":0,
            "recovery_status":"HOLD_TASK_LEASE_AND_PEER_ACK_UNVERIFIED",
            "authority_delta":0}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args=p.parse_args()
    state=json.loads(Path(STATE).read_text())
    cid=state.get("last_cycle_id")
    if not CYCLE.fullmatch(str(cid)):
        raise ValueError("BELL_CYCLE_ID")
    receipt=json.loads(Path("demiurge/conductor/runs",cid+".json").read_text())
    observation=audit()
    report=witness(state,receipt,observation["topology"])
    report["manifest_sha"]=observation["manifest_sha"]
    report["manifest_sha256"]=observation["manifest_sha256"]
    report["observation_counts"]=observation["observation_counts"]
    report["bound_count"]=observation["bound_count"]
    report["canonical_count"]=observation["canonical_count"]
    # Expose observed peer metadata, not peer-originated acknowledgment.
    report["designated_peer_observations"] = {}
    for role in ("designated_primary", "designated_backup"):
        key = report[role]
        peer = observation["topology"].get(key, {})
        observed = peer.get("observation", {})
        report["designated_peer_observations"][role] = {
            "organ": key,
            "repository": peer.get("repository"),
            "workflow": peer.get("workflow"),
            "observation_state": observed.get("state", "UNKNOWN"),
            "observed_run_id": observed.get("run_id"),
            "observed_run_updated_at": observed.get("updated_at"),
            "observed_run_source_sha": observed.get("source_sha"),
            "observed_run_conclusion": observed.get("conclusion"),
            "scope": "RUN_METADATA_ONLY",
            "peer_ack_verified": False,
        }
    report["designated_peer_observations_at"] = observation["observed_at"]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("BELL_R12_WITNESS",json.dumps(report,sort_keys=True))

if __name__=="__main__":
    main()
