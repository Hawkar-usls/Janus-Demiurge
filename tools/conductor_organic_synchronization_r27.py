"""Three independent, read-only synchronization measurements for existing CONDUCTOR.

Workflow time bounds are not proof of native computation. Node receipts are
not model lineage. BEETLE processing is not scientific validation or learning.
No dispatch, repair, training, budget, or promotion authority is granted.
"""
from __future__ import annotations
import base64
import hashlib
import json
import pathlib
import re
import sys
from datetime import datetime, timedelta, timezone
from tools.conductor_organism_observation import gh_read
from tools.beetle_runtime_consumer import validate_queue, STATUS, CAPABILITIES

REPO = "Hawkar-usls/Janus-Demiurge"
LAPIS = "Hawkar-usls/janus-lapis"
SHA = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
WINDOW_HOURS = 6


def time_value(value):
    if not isinstance(value, str):
        return None
    try:
        t = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return t.astimezone(timezone.utc) if t.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def temporal(report):
    end = time_value(report.get("observed_at"))
    if end is None:
        raise ValueError("OBSERVATION_TIME")
    start = end - timedelta(hours=WINDOW_HOURS)
    intervals = {}
    unknown = []
    for key, organ in report["organs"].items():
        observation = organ["observation"]
        spans = []
        if observation.get("state") == "RUN_HISTORY_OBSERVED":
            for run in observation.get("runs", []):
                if (run.get("head_branch") != "main" or run.get("status") != "completed"
                        or run.get("run_attempt") != 1 or type(run.get("id")) is not int):
                    continue
                a = time_value(run.get("run_started_at"))
                b = time_value(run.get("updated_at"))
                if a is None or b is None or a >= b or b > end:
                    continue
                if b > start and a < end:
                    spans.append((max(a, start), min(b, end), run["id"]))
        if spans:
            intervals[key] = spans
        else:
            unknown.append(key)
    points = sorted({x for spans in intervals.values() for a,b,_ in spans for x in (a,b)})
    best = []
    best_start = best_end = None
    for a,b in zip(points, points[1:]):
        active = sorted(k for k,spans in intervals.items() if any(s<=a<e for s,e,_ in spans))
        if len(active)>len(best):
            best,best_start,best_end = active,a,b
    return {
        "basis":"SAMPLED_COMPLETED_MAIN_WORKFLOW_ENVELOPES_NOT_JOB_COMPUTE",
        "window_hours":WINDOW_HOURS, "sample_limit_per_repo":10,
        "window_start":start.isoformat(),"window_end":end.isoformat(),
        "members_with_intervals":len(intervals),"unknown_members":sorted(unknown),
        "peak_observed_workflow_overlap":len(best),"peak_members":best,
        "peak_start":best_start.isoformat() if best_start else None,
        "peak_end":best_end.isoformat() if best_end else None,
        "native_simultaneous_compute":None,"all_organs_simultaneous":"UNKNOWN",
        "coverage_is_not_liveness":True,
        "intervals":{k:[{"start":a.isoformat(),"end":b.isoformat(),"run_id":rid}
                        for a,b,rid in spans] for k,spans in intervals.items()}
    }


def generations(report, mesh=None):
    # R2.6 already verifies immutable receipt bytes and exact node provenance.
    # A matching manifest is membership compatibility, not shared model weights.
    eligible = isinstance(mesh,dict) and mesh.get("schema")=="janus.conductor.homeostasis.v2.6" and mesh.get("manifest_sha")==report["manifest_sha"]
    nodes = mesh.get("nodes",{}) if eligible else {}
    states = {}
    for key in report["organs"]:
        item = nodes.get(key,{})
        state = item.get("status","HOLD_NO_VERIFIED_LOCAL_NODE_RECEIPT")
        states[key] = {"membership_generation":state, "model_lineage":"UNKNOWN"}
    return {"basis":"EXISTING_R26_NODE_RECEIPTS_ONLY",
            "manifest_sha":report["manifest_sha"],
            "r26_report_present":bool(eligible),
            "matching_recent_node_receipts":sum(v["membership_generation"]=="RECENT_VERIFIED_NODE_OBSERVATION" for v in states.values()),
            "members":states,"all_model_generations_consistent":"UNKNOWN"}


def pinned_head(read,repo,branch):
    obj=read(f"repos/{repo}/commits/{branch}")
    sha=obj.get("sha") if isinstance(obj,dict) else None
    if not isinstance(sha,str) or not SHA.fullmatch(sha):
        raise ValueError("BRANCH_HEAD_UNKNOWN")
    return sha


def pinned_file(read,repo,path,sha):
    obj=read(f"repos/{repo}/contents/{path}?ref={sha}")
    if not isinstance(obj,dict) or obj.get("encoding")!="base64" or obj.get("path")!=path:
        raise ValueError("PINNED_FILE_UNKNOWN")
    encoded=obj.get("content")
    if not isinstance(encoded,str) or len(encoded)>1400000:
        raise ValueError("FILE_BOUND")
    raw=base64.b64decode("".join(encoded.split()),validate=True)
    if len(raw)>1048576 or obj.get("sha")!=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest():
        raise ValueError("GIT_BLOB_BINDING")
    value=json.loads(raw)
    if not isinstance(value,dict):
        raise ValueError("JSON_OBJECT_REQUIRED")
    return value,hashlib.sha256(raw).hexdigest()


def exchange(read=gh_read):
    out={"route":"LAPIS_BEETLE_TO_DEMIURGE","status":"UNKNOWN",
         "sender_head":None,"receiver_head":None,"queued":None,
         "inbox_cursor":None,"processing_cursor":None,"verified_latest_processed_packet":None,
         "pending_delivery":None,"pending_processing":None,
         "scientific_validation":False,"native_learning":False}
    try:
        sender=pinned_head(read,LAPIS,"beetle-state")
        receiver=pinned_head(read,REPO,"beetle-memory")
        queue,_=pinned_file(read,LAPIS,"data/beetle-state/mirrors/Hawkar-usls__Janus-Demiurge/delivery.json",sender)
        ack,_=pinned_file(read,REPO,"data/beetle-inbox/ACK.json",receiver)
        delivered=validate_queue(queue,ack)
        proc,_=pinned_file(read,REPO,"data/beetle-runtime/PROCESSING_ACK.json",receiver)
        n=proc.get("last_sequence")
        if (proc.get("schema")!="janus.beetle.processing_ack.v1"
            or proc.get("target_repository")!=REPO or proc.get("status")!=STATUS
            or type(n) is not int or not 1<=n<=len(delivered)):
            raise ValueError("PROCESSING_CURSOR_BINDING")
        entry=delivered[n-1]
        batch=entry["batch_id"]
        if proc.get("batch_id")!=batch:
            raise ValueError("PROCESSING_BATCH_BINDING")
        packet,packet_hash=pinned_file(read,REPO,f"data/beetle-inbox/batches/{batch}.json",receiver)
        receipt,receipt_hash=pinned_file(read,REPO,f"data/beetle-runtime/receipts/{batch}.json",receiver)
        result,result_hash=pinned_file(read,REPO,f"data/beetle-runtime/results/{batch}.json",receiver)
        if (packet_hash!=entry["sha256"] or packet.get("batch_id")!=batch
            or packet.get("schema")!="janus.beetle.repo_memory_batch.v1"
            or packet.get("target_repository")!=REPO
            or proc.get("receipt_sha256")!=receipt_hash
            or receipt.get("result_sha256")!=result_hash
            or receipt.get("schema")!="janus.beetle.processing_receipt.v1"
            or result.get("schema")!="janus.beetle.triage_result.v1"
            or receipt.get("authority_delta")!=0 or result.get("capabilities")!=CAPABILITIES
            or not isinstance(proc.get("processor_sha256"),str)
            or not HEX64.fullmatch(proc["processor_sha256"])):
            raise ValueError("PACKET_RECEIPT_RESULT_BINDING")
        for obj in (receipt,result):
            if (obj.get("batch_id")!=batch or obj.get("sequence")!=n
                or obj.get("input_sha256")!=packet_hash or obj.get("status")!=STATUS
                or obj.get("processor_sha256")!=proc["processor_sha256"]):
                raise ValueError("RESULT_SCOPE_BINDING")
        total=len(queue["entries"])
        # R3.11AA: bind time landmarks to the exact validated packet.
        # A receiver cursor for another packet is NOT its delivery timestamp.
        created=time_value(entry.get("created_at"))
        acknowledged=time_value(ack.get("acknowledged_at")) if n==len(delivered) and ack.get("batch_id")==batch else None
        observed=datetime.now(timezone.utc)
        interval=(acknowledged-created).total_seconds() if created is not None and acknowledged is not None and created<=acknowledged else None
        chronology={
            "source_queue_created_at":created.isoformat() if created else None,
            "receiver_acknowledged_at":acknowledged.isoformat() if acknowledged else None,
            "triage_receipt_verified_at":observed.isoformat(),
            "triage_execution_time":None,
            "queue_to_ack_recorded_seconds":interval,
            "clock_scope":"cross-component recorded timestamps; no verified clock skew bound; not pure transport duration",
            "task_demand_at":None,"knowledge_applied_at":None,"utility_verified_at":None,
            "demand_lead_seconds":None,"unused_or_expired":None,
            "source_manifest_commit":sender,"receiver_snapshot_commit":receiver,
            "source_packet_sha256":packet_hash,"processing_receipt_sha256":receipt_hash,
            "status":"DELIVERY_AND_TRIAGE_VERIFIED__DEMAND_UNKNOWN","authority":False
        }
        out.update(epistemic_chronology=chronology,status="LATEST_PACKET_BYTES_AND_TRIAGE_RECEIPT_MATCH",
                   sender_head=sender,receiver_head=receiver,queued=total,
                   inbox_cursor=len(delivered),processing_cursor=n,
                   verified_latest_processed_packet={"sequence":n,"batch_id":batch,
                       "packet_sha256":packet_hash,"receipt_sha256":receipt_hash,"result_sha256":result_hash},
                   pending_delivery=total-len(delivered),pending_processing=len(delivered)-n)
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError):
        out["status"]="HOLD_MISSING_OR_INCONSISTENT_EVIDENCE"
    return out


def main():
    report=json.loads(pathlib.Path(sys.argv[1]).read_text())
    mesh_path=pathlib.Path(sys.argv[2])
    mesh=json.loads(mesh_path.read_text()) if mesh_path.is_file() else None
    result={"schema":"janus.conductor.organic_synchronization.r27.v1",
            "manifest_sha":report["manifest_sha"],"members":len(report["organs"]),
            "observed_at":report["observed_at"],"temporal":temporal(report),
            "generational":generations(report,mesh),"causal_exchange":exchange(),
            "dispatch_count":0,"authority_delta":0,"paid_budget":0,
            "production_promotion":False,"organism_status":"HOLD_UNPROVEN_SYNCHRONIZATION"}
    pathlib.Path(sys.argv[3]).write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print("ORGANIC_SYNCHRONIZATION_R27",json.dumps({
        "members":result["members"],"peak_workflow_envelopes":result["temporal"]["peak_observed_workflow_overlap"],
        "generation_matches":result["generational"]["matching_recent_node_receipts"],
        "exchange":result["causal_exchange"]["status"],
        "pending_delivery":result["causal_exchange"]["pending_delivery"],
        "pending_processing":result["causal_exchange"]["pending_processing"],
        "organism_status":result["organism_status"]},sort_keys=True))


if __name__=="__main__":
    main()
