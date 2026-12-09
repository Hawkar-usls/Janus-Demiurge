"""Prospective native task observer. Read-only, never authorizes action or learning."""
from __future__ import annotations
import argparse, datetime, hashlib, json, os, re, subprocess, tempfile
from pathlib import Path
from tools.beetle_runtime_consumer import load_context
from janus_model.outcome_memory import _validate_previous
from janus_model.extensions import temporal_address as nimb

def canonical(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads(p.read_bytes())
def filehash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def seal(body): return dict(body,receipt_sha256=sha(canonical(body)))
def verify(doc):
    b=dict(doc); h=b.pop("receipt_sha256",None);require(h==sha(canonical(b)),"RECEIPT_HASH");return b
def save(path,doc):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f: json.dump(doc,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
def research_info(p):
    s=read(p);b=dict(s);h=b.pop("context_sha256")
    require(h==sha(canonical(b)),"RESEARCH_HASH")
    require(s["schema"]=="janus.research_spine.v1" and s["claim_ceiling"]["target_local_verify_required"] is True,"RESEARCH_GATE")
    beetle=s["research_spine"].get("beetle")
    routes=[]
    if beetle:
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"context.json";f.write_bytes(canonical(beetle));beetle=load_context(f)
        routes=[{k:r[k] for k in ("batch_id","input_sha256","candidate_id","context_id","source_url","direction_id") if k in r} for r in beetle["research_routes"]]
    return {"context_sha256":h,"beetle_context_sha256":beetle["context_sha256"] if beetle else None,
            "beetle_sequence":beetle["last_processed_sequence"] if beetle else None,"routes":routes}
def tasks(path):
    c=read(path);require(c["schema"]=="janus.native_repair_candidate_set.v1","TASK_SCHEMA")
    rows=c["candidates"];ids=[r["candidate_id"] for r in rows]
    require(len(ids)==len(set(ids)) and ids.count("NO_ACTION")==1,"TASK_IDS")
    out=[]
    for r in rows:
        if r["candidate_id"]=="NO_ACTION": continue
        t=r["target"];require(re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",t["repository"]),"TARGET_REPO")
        require(re.fullmatch(r"[0-9a-f]{40,64}",t["expected_target_commit"]),"TARGET_PIN")
        out.append({"candidate_id":r["candidate_id"],"candidate_sha256":sha(canonical(r)),"target":t,
                    "priority_class":r.get("priority_class"),"verification_profile":r.get("verification_profile"),
                    "forecast_utility":None,"forecast_status":"UNKNOWN_NATIVE_TACHYON_NOT_CONNECTED"})
    return out
def freeze(a):
    task_rows=tasks(a.candidates);ctx=research_info(a.research)
    mem=_validate_previous(a.outcomes)
    ck=filehash(a.checkpoint) if a.checkpoint else a.checkpoint_hash
    require(re.fullmatch("[0-9a-f]{64}",ck or ""),"CHECKPOINT_HASH")
    organ=read(a.organ_context) if a.organ_context else None
    b={"schema":"janus.r25c.native_pre_task.v1","created_utc":utc(),"run_id":os.environ.get("GITHUB_RUN_ID"),
       "run_attempt":os.environ.get("GITHUB_RUN_ATTEMPT"),"source_sha":os.environ.get("GITHUB_SHA"),
       "mode":a.mode,"candidate_set_sha256":filehash(a.candidates),"checkpoint_sha256":ck,
       "checkpoint_bytes_verified":a.checkpoint is not None,"organ_context_sha256":organ.get("context_sha256") if organ else None,
       "research":ctx,"tasks":task_rows,"prior_verified_outcome_count":len(mem),
       "paired_assignment":None,"key_rowan_budget_receipt":None,"forecast_utility":None,
       "training_admitted":False,"authority_delta":0}
    doc=seal(b);save(a.out,doc);print("R25C_PRE",json.dumps(doc,sort_keys=True),flush=True)
def observe(a):
    f=read(a.pre);b=verify(f)
    require(b["schema"]=="janus.r25c.native_pre_task.v1","PRE_SCHEMA")
    require(b["run_id"]==os.environ.get("GITHUB_RUN_ID") and b["run_attempt"]==os.environ.get("GITHUB_RUN_ATTEMPT"),"RUN_BINDING")
    require(b["candidate_set_sha256"]==filehash(a.candidates),"TASK_CHANGED")
    d=read(a.decision)
    require(d["native_model_decision"] is True and d["checkpoint_sha256"]==b["checkpoint_sha256"],"CHECKPOINT_BINDING")
    require(d["candidate_set_sha256"]==b["candidate_set_sha256"] and d["organ_context_sha256"]==b["organ_context_sha256"],"DECISION_INPUT_BINDING")
    require(d["research_context_sha256"]==b["research"]["context_sha256"],"RESEARCH_BINDING")
    selected=d["selected"]["candidate_id"]
    require(selected=="NO_ACTION" or selected in {t["candidate_id"] for t in b["tasks"]},"SELECTED_UNKNOWN")
    out=seal({"schema":"janus.r25c.native_observation.v1","pre_receipt_sha256":f["receipt_sha256"],
              "created_utc":utc(),"decision_sha256":filehash(a.decision),"decision_id":d["decision_id"],
              "selected_candidate_id":selected,"proposal_id":None if selected=="NO_ACTION" else "jpatch-"+d["decision_id"],
              "status":"UNKNOWN_NO_ACTION" if selected=="NO_ACTION" else "AWAITING_TARGET_LOCAL_VERIFICATION",
              "causal_utility":None,"training_admitted":False,"authority_delta":0})
    save(a.out,out);print("R25C_OBSERVED",json.dumps(out,sort_keys=True),flush=True)
def target_audit(a):
    f=read(a.pre);b=verify(f);require(b["mode"]=="READ_ONLY_TARGET_ADMISSION","MODE")
    rows=[]
    for t in b["tasks"]:
        target=t["target"];ref=target["ref"];require(ref=="main","REF")
        j=json.loads(subprocess.check_output(["gh","api",f"repos/{target['repository']}/branches/main"],timeout=30))
        current=j["commit"]["sha"];expected=target["expected_target_commit"]
        rows.append({"candidate_id":t["candidate_id"],"target_repository":target["repository"],
                     "expected_target_commit":expected,"observed_target_commit":current,
                     "status":"BASE_MATCH_AWAITING_REAL_TASK" if current==expected else "UNKNOWN_STALE_TARGET_BASE",
                     "causal_utility":None,"training_admitted":False})
    ledger=nimb.Ledger()
    g=ledger.append("GENESIS","r25c-intake",{"parents":[],"checkpoint_sha256":b["checkpoint_sha256"],"evidence_sha256":f["receipt_sha256"],"outcome":"OBSERVED"})
    ledger.append("ADVANCE","r25c-target-admission",{"parents":[g["id"]],"checkpoint_sha256":b["checkpoint_sha256"],"evidence_sha256":sha(canonical(rows)),"outcome":"OBSERVED"})
    save(a.out.parent/"nimb-journal.json",ledger.document())
    require(nimb.load(a.out.parent/"nimb-journal.json",ledger.tip).document()==ledger.document(),"NIMB_REPLAY")
    doc=seal({"schema":"janus.r25c.target_admission.v1","created_utc":utc(),"pre_receipt_sha256":f["receipt_sha256"],
        "run_id":os.environ.get("GITHUB_RUN_ID"),"tasks":rows,"beetle_routes":len(b["research"]["routes"]),
        "prior_verified_outcomes":b["prior_verified_outcome_count"],"nimb_tip":ledger.tip,"nimb_replay":True,
        "actual_native_decision_executed":False,"paired_tasks":0,"admitted_training_rows":0,"new_weights":0,
        "paid_calls":0,"scientific_status":"HOLD","GS_delta_awarded":0})
    save(a.out,doc);print("R25C_RESULT",json.dumps(doc,sort_keys=True),flush=True)
def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest="cmd",required=True)
    f=sp.add_parser("freeze")
    for name in ("candidates","research","outcomes","out"):f.add_argument("--"+name,type=Path,required=True)
    f.add_argument("--checkpoint",type=Path);f.add_argument("--checkpoint-hash");f.add_argument("--organ-context",type=Path)
    f.add_argument("--mode",choices=["NATIVE_DECISION","READ_ONLY_TARGET_ADMISSION"],required=True)
    o=sp.add_parser("observe")
    for name in ("pre","candidates","decision","out"):o.add_argument("--"+name,type=Path,required=True)
    t=sp.add_parser("target-audit");t.add_argument("--pre",type=Path,required=True);t.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.cmd=="freeze":
        require(a.mode!="NATIVE_DECISION" or (a.checkpoint is not None and a.organ_context is not None),"NATIVE_INPUTS")
        freeze(a)
    elif a.cmd=="observe":observe(a)
    else:target_audit(a)
if __name__=="__main__":main()
