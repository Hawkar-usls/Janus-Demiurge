"""R3.8: existing CONDUCTOR's bounded, read-only organic feedback intake.
No new workflow, dispatch, learning admission, provider call or write to other organs.
Durability: the existing serialized Conductor state writer persists the returned cursor.
"""
from __future__ import annotations
import base64
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote
from tools.conductor_organism_observation import gh_read

SCHEMA = "janus.conductor.agape_metabolism.v1"
GENESIS = "Hawkar-usls/Janus_Genesis"
DEMIURGE = "Hawkar-usls/Janus-Demiurge"
AGAPE = "Hawkar-usls/Janus-AGAPE"
STATE_BRANCH = "janus/habitat-cloud-state"
STATE_PATH = "state/habitat_cloud_home/STATE.json"
WORKFLOW = ".github/workflows/janus-habitat-cloud-home-v1.yml"
PINNED = (
    (GENESIS, "361e345333aa6dcfa92c732b92d75107d235b32c", "genesis", 48562257180, "9a476fd5d1edd0a9c057764de4987dd8e4d926c324a6e67b9235b23e90a0455f"),
    (DEMIURGE, "783cf22df25af7908d96b87317e59cb3e231a95f", "conductor", 48562265291, "6a125de7c116c9136b4fe48236ee30ffbb320e840a5892f3883ae90f3682d892"),
    (AGAPE, "a193fcd78f87a8ff7fe8375058ee2e396d7d3dddcc309f72123215e5771b9a66", "agape", 48562273399, "2db02ddba4b5d138a7736f6aaa3b33a9284b6e819864bf2ce57cd06716eb7e6d"),
    (DEMIURGE, "7eb0b29414bb5a26f7460353a459684b533e3b8f", "closure", 48562459393, "c34124bac4e3eec791c417fdd09b865089e5d8f45972c2620ec7e2d25393c613"),
)
REV = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
H64 = re.compile(r"[0-9a-f]{64}")
def need(ok, code):
    if not ok: raise ValueError(code)
def sha(raw): return hashlib.sha256(raw).hexdigest()
def digest(obj):
    return sha(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode())
def obj(read, endpoint):
    data=read(endpoint)
    need(isinstance(data,dict),"REMOTE_UNKNOWN")
    return data
def exact_file(read,repo,rev,path,limit=800000):
    need(isinstance(rev,str) and REV.fullmatch(rev),"REVISION_UNKNOWN")
    item=obj(read,f"repos/{repo}/contents/{quote(path,safe='/')}?ref={rev}")
    need(item.get("type")=="file" and item.get("encoding")=="base64","FILE_UNKNOWN")
    raw=base64.b64decode("".join(item["content"].split()),validate=True)
    need(0<len(raw)<=limit and len(raw)==item.get("size"),"FILE_SIZE")
    blob=item.get("sha","")
    need(isinstance(blob,str) and REV.fullmatch(blob),"BLOB_UNKNOWN")
    algo=hashlib.sha1 if len(blob)==40 else hashlib.sha256
    need(algo(f"blob {len(raw)}".encode()+b"\0"+raw).hexdigest()==blob,"BLOB_MISMATCH")
    row=json.loads(raw);need(isinstance(row,dict),"JSON_OBJECT_REQUIRED")
    return row,sha(raw)
def verify_run(read,repo,rid,head,workflow,event=None,attempt=None):
    run=obj(read,f"repos/{repo}/actions/runs/{rid}")
    need(run.get("id")==rid and run.get("head_sha")==head and run.get("path")==workflow and
         run.get("status")=="completed" and run.get("conclusion")=="success" and
         (run.get("head_repository") or {}).get("full_name","").lower()==repo.lower(),"RUN_PROVENANCE_HOLD")
    if event is not None:need(run.get("event")==event,"EVENT_MISMATCH")
    if attempt is not None:need(run.get("run_attempt")==attempt,"ATTEMPT_MISMATCH")
    return run
def import_r37(read):
    receipts={}
    for repo,commit,stage,rid,expected in PINNED:
        row,h=exact_file(read,repo,commit,f"r37-feedback/{stage}.json")
        need(h==expected and row.get("stage")==stage and row.get("repository")==repo and row.get("run_id")==rid and row.get("authority_delta")==0 and row.get("production_promoted") is False,"R37_RECEIPT_MISMATCH")
        need(row.get("trial")=="AGAPE-R37-GENESIS-E94-FEEDBACK-20261210-01","TRIAL_MISMATCH")
        need(row.get("receipt_sha256")==digest({k:v for k,v in row.items() if k!="receipt_sha256"}),"RECEIPT_HASH_MISMATCH")
        verify_run(read,repo,rid,row["workflow_head"],f".github/workflows/agape-r37-{stage}.yml","push",1)
        for edge in row["edges"]:
            other=next((v for v in receipts.values() if v["receipt_sha256"]==edge["receipt_sha256"]),None)
            need(other is not None and edge["run_id"]==other["run_id"] and edge["repo"]==other["repository"],"EDGE_MISMATCH")
            pin=next(p for p in PINNED if p[2]==other["stage"])
            need(edge["commit"]==pin[1] and edge["sha256"]==pin[4],"EDGE_SOURCE_MISMATCH")
        receipts[stage]=row
    g,c,a,z=(receipts[x] for x in ("genesis","conductor","agape","closure"))
    need([len(receipts[x]["edges"]) for x in ("genesis","conductor","agape","closure")]==[0,1,2,3],"EDGE_COUNT")
    need(z["payload"]["summary"]["status"]=="BOUNDED_CAUSAL_FEEDBACK_CLOSED","CLOSURE_HOLD")
    need(g["payload"]["historical_negative"]["training_allowed"] is False and a["payload"]["summary"]["historical_negative_training_allowed"] is False,"NEGATIVE_TRAINING_HOLD")
    e=g["payload"]["experience"];need(digest(e["rows"])==e["rows_sha256"]==a["payload"]["source_experience_sha256"]==z["payload"]["input_experience_sha256"],"EXPERIENCE_MISMATCH")
    f=a["payload"]["freeze"];need(digest(f)==a["payload"]["freeze_sha256"],"WEIGHTS_HASH_MISMATCH")
    for m in f["models"].values():need(digest([m["h"],m["w"]])==m["after"],"HEAD_HASH_MISMATCH")
    s=a["payload"]["summary"];need(s["prior_weight_sets_verified"]==6 and s["promoted"] is False and s["gs"]==0,"PROMOTION_HOLD")
    return {"closure_receipt_sha256":z["receipt_sha256"],"source_experience_sha256":e["rows_sha256"],"candidate_generation_sha256":a["payload"]["freeze_sha256"],"selected_candidate_id":s["selected"],"historical_training_examples":s["fit_cases"],"historical_test_examples":s["test_cases"],"trained_heads":s["trained_heads"],"prior_weight_sets_verified":6,"scientific_grade":"NOT_ADMITTED","source":"EXACT_HISTORICAL_R37","training_eligible":False}
def home(read):
    head=obj(read,f"repos/{GENESIS}/commits/{quote(STATE_BRANCH,safe='')}")["sha"]
    state,_=exact_file(read,GENESIS,head,STATE_PATH,64000)
    need(state.get("schema")=="JANUS_HABITAT_CLOUD_HOME_STATE_V1" and state.get("authority_delta")==0 and state.get("source_writeback_default")=="DENY" and state.get("pc_required") is False and state.get("cloud_execution_required") is True,"HOME_STATE_HOLD")
    seq=state["sequence"];rid=int(state["last_run_id"]);path=state["checkpoint_head"]
    need(type(seq) is int and seq>0 and rid>0 and isinstance(path,str) and re.fullmatch(r"state/habitat_cloud_home/receipts/[0-9]{8}-[0-9]+-[0-9]+\.json",path) and path==state["handoff_head"],"HOME_PATH_HOLD")
    rec,h=exact_file(read,GENESIS,head,path,64000)
    attempt=rec["run_attempt"];event=rec["event"];source=rec["source_main_sha"]
    need(type(attempt) is int and attempt>0 and event in ("workflow_run","workflow_dispatch","schedule","push") and isinstance(source,str) and REV.fullmatch(source),"HOME_EVENT_HOLD")
    ident=f"{rid}:{attempt}:{event}:{source}:{seq}"
    need(path==f"state/habitat_cloud_home/receipts/{seq:08d}-{rid}-{attempt}.json" and h==state["last_receipt_sha256"] and rec["schema"]=="JANUS_HABITAT_CLOUD_HOME_RECEIPT_V1" and rec["sequence"]==seq and rec["run_id"]==str(rid) and rec["event_id"]==ident and rec["dedupe_key"]==sha(ident.encode()) and source==state["source_main_sha"] and rec["authority_delta"]==0,"HOME_RECEIPT_HOLD")
    need(all(rec.get(k) is False for k in ("pc_dependency_observed","remote_desktop_dependency_observed","nas_dependency_observed","hidden_session_context_used","source_writeback_observed","destructive_action")),"HOME_AUTHORITY_HOLD")
    run=verify_run(read,GENESIS,rid,source,WORKFLOW,event,attempt)
    need(run["head_branch"]=="main","HOME_BRANCH_HOLD")
    jobs=obj(read,f"repos/{GENESIS}/actions/runs/{rid}/attempts/{attempt}/jobs?per_page=100")
    need(jobs.get("total_count")==len(jobs.get("jobs",[])) and jobs["total_count"]<=100,"HOME_JOB_INVENTORY_HOLD")
    for name in ("contract","cloud-worker-a","cloud-worker-b"):
        found=[j for j in jobs["jobs"] if j.get("name")==name]
        need(len(found)==1 and found[0].get("status")=="completed" and found[0].get("conclusion")=="success","HOME_WORKER_HOLD")
    # A successful HOME checkpoint is not a measured task outcome or admission.
    return {"sequence":seq,"run_id":rid,"run_attempt":attempt,"event":event,"state_commit":head,"receipt_sha256":h,"execute_status":rec.get("execute_status","UNKNOWN"),"training_eligible":False}
def transition(previous,observed):
    if previous is None:return "NEW_OBSERVATION"
    if observed["sequence"]<previous["sequence"]:return "HOLD_SEQUENCE_ROLLBACK"
    if observed["sequence"]==previous["sequence"]:
        return "IDEMPOTENT" if observed["receipt_sha256"]==previous["receipt_sha256"] else "HOLD_CONFLICT"
    if observed["run_id"]==previous["run_id"] and observed["run_attempt"]==previous["run_attempt"]:return "HOLD_REPLAY"
    return "NEW_OBSERVATION"
def collect(previous=None,read=gh_read):
    previous=previous or {}
    need(not previous or previous.get("schema")==SCHEMA,"CURSOR_SCHEMA_HOLD")
    out={"schema":SCHEMA,"status":"HOLD","r37":previous.get("r37"),"home_cursor":previous.get("home_cursor"),"home_result":"UNKNOWN","r37_result":"UNKNOWN","training_eligible_count":0,"authority_delta":0,"paid_allowed":False,"dispatch_count":0,"new_training_count":0}
    if out["r37"] is None:
        try:out["r37"]=import_r37(read);out["r37_result"]="HISTORICAL_CANDIDATE_IMPORTED"
        except (ValueError,KeyError,TypeError,AttributeError,OverflowError) as exc:out["r37_result"]="HOLD_"+str(exc)[:100]
    else:out["r37_result"]="ALREADY_IMPORTED_NO_RETRAIN"
    try:
        o=home(read);out["home_result"]=transition(out["home_cursor"],o)
        if out["home_result"]=="NEW_OBSERVATION":out["home_cursor"]=o
    except (ValueError,KeyError,TypeError,AttributeError,OverflowError) as exc:out["home_result"]="HOLD_"+str(exc)[:100]
    if out["r37"] is not None and out["home_result"] in ("NEW_OBSERVATION","IDEMPOTENT"):out["status"]="FEEDBACK_OBSERVED_TRAINING_HOLD"
    return out
def signal(report):
    # Bounded structured metadata only, not source text or training instructions.
    summary={"schema":SCHEMA,"status":report["status"],"state":report["home_result"],"training_eligible_count":0,"last_training_status":"HOLD_NO_ADMITTED_FRESH_OUTCOME","selected_candidate_id":(report["r37"] or {}).get("selected_candidate_id"),"record_count":int(report["r37"] is not None)+int(report["home_cursor"] is not None)}
    return {"path":"conductor:agape-metabolism","sha256":digest(report),"summary":summary}
def main():
    import sys
    p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True)
    first=collect();second=collect(first)
    result={"first":first,"second":second,"no_retrain":second["new_training_count"]==0,"authority_delta":0}
    p.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print("R38_PROBE",json.dumps(result,sort_keys=True))
    need(first["r37_result"]=="HISTORICAL_CANDIDATE_IMPORTED" and second["r37_result"]=="ALREADY_IMPORTED_NO_RETRAIN","R37_PROBE_HOLD")
    # A concurrent HOME tick may change the cursor; never classify it as a failure of the transport.
    need(first["home_result"]=="NEW_OBSERVATION" and second["home_result"] in ("IDEMPOTENT","NEW_OBSERVATION"),"HOME_PROBE_HOLD")
if __name__=="__main__":main()
