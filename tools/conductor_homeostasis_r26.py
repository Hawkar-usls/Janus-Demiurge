"""Evidence-bound mesh reconciliation, inspired by ESSENCE LoRA lineage and NIMB.

Read-only examination. No new training, agent migration, dispatch or cache eviction.
GitHub artifact provenance + pinned byte digests are required for historical witnesses.
"""
from __future__ import annotations
import hashlib
import json
import pathlib
import sys
from datetime import datetime, timezone
from tools.conductor_organism_observation import gh_read

WITNESSES = {
    "cinema": ("Hawkar-usls/Janus_Cinema", 48363327113,
               "a712f8e911f4c5ddc87c86dec16ca182840a8e4c090cd82678bc0a6adcbd829c",
               "7ea41a90f520094ed32f34acc77cecd05bddf1556e637f44935533c14ca3cf8a"),
    "hypothesis_metabolism": ("Hawkar-usls/janus-lapis", 48364027854,
               "34b13e0ee25b954549feee0e7d9849806d033e90",
               "b158391bf35a20c9688f85abfab5383f49ff37aa6336be83747ccac58e11b73f"),
}
CAP = 9_000_000_000
MAX_AGE_SECONDS = 8*3600

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def parse_time(value):
    return datetime.fromisoformat(value.replace("Z","+00:00"))

def witness(key, path, read=gh_read):
    repo, run_id, head, expected = WITNESSES[key]
    raw = pathlib.Path(path).read_bytes()
    if len(raw) > 16384 or sha(raw) != expected:
        raise ValueError("RECEIPT_HASH_HOLD:"+key)
    row = json.loads(raw)
    run = read(f"repos/{repo}/actions/runs/{run_id}/attempts/1")
    if not run or not (run.get("id")==run_id and run.get("head_sha")==head
        and run.get("head_branch")=="main" and run.get("event")=="push"
        and run.get("path")==".github/workflows/conductor-repository-node.yml"
        and run.get("status")=="completed" and run.get("conclusion")=="success"
        and run.get("run_attempt")==1
        and (run.get("head_repository") or {}).get("full_name","").lower()==repo.lower()):
        raise ValueError("RUN_PROVENANCE_HOLD:"+key)
    if not (row.get("schema")=="janus.conductor.node_observation.v1"
        and row.get("repository","").lower()==repo.lower() and row.get("organ_key")==key
        and row.get("run_id")==str(run_id) and row.get("run_attempt")=="1"
        and row.get("execution_sha")==head and row.get("state")=="LOCAL_NODE_OBSERVED"
        and row.get("authority_delta")==0 and row.get("dispatch_count")==0
        and row.get("paid_allowed") is False):
        raise ValueError("RECEIPT_BINDING_HOLD:"+key)
    return {**row,"receipt_sha256":expected,"observed_run_completed_at":run["updated_at"]}

def reconcile_generation(receipt, manifest_sha, latest_run, now):
    # A newer failure or missing observation cannot be masked by an old PASS.
    if not isinstance(latest_run, dict):
        return "HOLD_LATEST_RUN_UNKNOWN"
    if latest_run.get("status") != "completed":
        return "HOLD_LATEST_RUN_NONTERMINAL"
    if latest_run.get("conclusion") != "success":
        return "RECOVERY_PROPOSAL_REQUIRED"
    if latest_run.get("id") != int(receipt["run_id"]) or latest_run.get("run_attempt") != int(receipt["run_attempt"]):
        return "HOLD_NEW_GENERATION_UNVERIFIED"
    if receipt["manifest_sha"] != manifest_sha:
        return "HOLD_MANIFEST_GENERATION_DRIFT"
    age = (now-parse_time(receipt["observed_run_completed_at"])).total_seconds()
    if age < 0 or age > MAX_AGE_SECONDS:
        return "HOLD_STALE_WITNESS"
    return "RECENT_VERIFIED_NODE_OBSERVATION"

def quota_state(data):
    n = data.get("active_caches_size_in_bytes") if isinstance(data,dict) else None
    if type(n) is not int or n < 0:
        return {"status":"UNKNOWN","used_bytes":None,"headroom_bytes":None}
    return {"status":"OBSERVED_CACHE_ONLY","used_bytes":n,"headroom_bytes":max(0,CAP-n)}

def observe_latest(repo, read):
    data = read(f"repos/{repo}/actions/workflows/conductor-repository-node.yml/runs?branch=main&per_page=1")
    if not isinstance(data,dict) or not isinstance(data.get("workflow_runs"),list):
        return None
    rows=data["workflow_runs"]
    if not rows or not isinstance(rows[0],dict):
        return None
    row=rows[0]
    if row.get("head_branch")!="main" or row.get("path")!=".github/workflows/conductor-repository-node.yml":
        return None
    return row

def main():
    report=json.loads(pathlib.Path(sys.argv[1]).read_text())
    now=datetime.now(timezone.utc)
    witnesses={k:witness(k,p) for k,p in zip(WITNESSES,sys.argv[2:4])}
    nodes={}
    for key,org in sorted(report["organs"].items()):
        repo=org.get("repository")
        if not repo:
            nodes[key]={"status":"PRIVATE_OR_UNBOUND_HOLD","agent_slots":None}
            continue
        if key not in witnesses:
            nodes[key]={"status":"HOLD_NO_VERIFIED_LOCAL_NODE_RECEIPT","agent_slots":None}
            continue
        r=witnesses[key]
        if repo.lower()!=r["repository"].lower():
            raise ValueError("CANONICAL_NODE_MISMATCH")
        latest=observe_latest(repo,gh_read)
        status=reconcile_generation(r,report["manifest_sha"],latest,now)
        nodes[key]={"status":status,"receipt":r,
                    "latest_run":latest.get("id") if latest else None,
                    "cache":quota_state(gh_read(f"repos/{repo}/actions/cache/usage")),
                    "agent_slots":None,"key_compute_reservation":"UNKNOWN",
                    "recovery_action":"PROPOSE_ONLY" if status=="RECOVERY_PROPOSAL_REQUIRED" else "NONE"}
    counts={}
    for row in nodes.values():
        counts[row["status"]]=counts.get(row["status"],0)+1
    output={"schema":"janus.conductor.homeostasis.v2.6","manifest_sha":report["manifest_sha"],
            "observed_at":now.isoformat(),"nodes":nodes,"counts":counts,
            "historical_main_receipts_imported":len(witnesses),
            "agent_allocation_status":"HOLD_NO_ADMITTED_KEY_RESERVATIONS_OR_AGENT_CAPACITY",
            "agent_migrations":0,"automatic_recovery":False,"authority_delta":0,
            "lineage_policy":{"parent_immutable":True,"new_generation_requires_receipt":True,
                              "cache_is_not_authority":True,"lora_training_performed":False},
            "organism_status":"HOLD"}
    pathlib.Path(sys.argv[4]).write_text(json.dumps(output,sort_keys=True,indent=2)+"\n")
    print("CONDUCTOR_R26_MESH_IMPORT=PASS",json.dumps({"counts":counts,"imported":len(witnesses),"agent_migrations":0},sort_keys=True))
if __name__=="__main__":
    main()
