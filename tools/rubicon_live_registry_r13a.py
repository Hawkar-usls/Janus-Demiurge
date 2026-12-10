"""Read current real Meta Registry history from the existing Conductor cycle.
No fabricated defects, external inference, registry mutation, or authority grant.
"""
import base64,copy,hashlib,json,os,re,subprocess
from pathlib import Path
from tools.beacon_external_receiver import seal,check,sha
from tools.key_external_ai_egress import prepare_engineering_advice
ROOT="Hawkar-usls/janus-meta-registry"
PATHS=("data/RENAISSANCE_R1_TRANSFER_001.json","data/RENAISSANCE_R2_TRANSFER_002.json","data/RENAISSANCE_R2_TRANSFER_002_FINAL.json","data/RENAISSANCE_R3_R4_TRANSFER_003.json","data/RENAISSANCE_R5_LIVE_INTEGRATION_004.json","data/RENAISSANCE_R6_FUNCTIONAL_ADMISSION_005.json")
PROPOSAL_SOURCE="data/RENAISSANCE.json"
MONKEY_FILE=Path("restored/monkey_patcher_r2_reviewed.py")
RUBICON_FILE=Path("restored/rubicon_builder_r1.cjs")
RECONCILIATION="data/RENAISSANCE_R13A_LINEAGE_RECONCILIATION_006.json"
RECONCILIATION_BLOB="7241e3401082817d8d925807aa21ccc28a17031b"
DEMIURGE="Hawkar-usls/Janus-Demiurge"
OUT=Path("demiurge/conductor/state/RUBICON_LIVE_REGISTRY_R13A.json")
def require(v,msg):
    if not v:raise ValueError(msg)
def gh(endpoint):
    p=subprocess.run(["gh","api","--method","GET",endpoint],capture_output=True,timeout=20)
    require(p.returncode==0 and len(p.stdout)<=2_000_000,"READ_FAILED")
    return json.loads(p.stdout)
def read(path,head):
    require(path in PATHS or path in (RECONCILIATION,PROPOSAL_SOURCE),"PATH_SCOPE")
    d=gh(f"repos/{ROOT}/contents/{path}?ref={head}")
    raw=base64.b64decode("".join(d["content"].split()),validate=True)
    b=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    require(d["path"]==path and d["sha"]==b and len(raw)<=100000,"BLOB_BINDING")
    return json.loads(raw),b
def git_blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()

def original_rubicon(head):
    require(git_blob(RUBICON_FILE.read_bytes())=="f096e61975b41e3f777589bd884291a2a966870b","RUBICON_CODE_PIN")
    doc,b=read(PROPOSAL_SOURCE,head)
    payload={"doc":doc,"source":{"repository":ROOT,"path":PROPOSAL_SOURCE,"commit":head,"blob":b}}
    js='const f=require("./restored/rubicon_builder_r1.cjs");const x=JSON.parse(require("fs").readFileSync(0,"utf8"));const plan=f.compileRubicon(x.doc,x.source);console.log(JSON.stringify({plan,queue:f.nextRubiconCycle(plan,[],3)}));'
    proc=subprocess.run(["node","-e",js],input=json.dumps(payload).encode(),capture_output=True,timeout=20)
    require(proc.returncode==0 and len(proc.stdout)<=100000,"RUBICON_EXECUTION")
    out=json.loads(proc.stdout)
    require(out["plan"]["status"]=="COMPILED_PROPOSALS" and out["plan"]["automatic_execution"] is False and out["queue"]["status"]=="REVIEW_QUEUE_ONLY","RUBICON_PLAN")
    matches=[x for x in out["queue"]["queue"] if x["template"]=="lineage-receipt" and x["organ"]=="Meta Registry"]
    require(len(matches)==1,"RUBICON_LINEAGE_ROUTE")
    return matches[0]

def transfer(d):
    # Three historical record forms; no inference from filename or date alone.
    t=d.get("candidate") or d.get("transfer") or d
    n=t.get("transfer_pr",t.get("pr"))
    h=t.get("transfer_head",t.get("head"))
    b=t.get("base")
    m=t.get("merge_commit")
    if type(n) is not int or not 1<=n<=1000000 or not isinstance(h,str) or not re.fullmatch("[a-f0-9]{40}",h):return None
    if any(x is not None and (not isinstance(x,str) or not re.fullmatch("[a-f0-9]{40}",x)) for x in (b,m)):return None
    return {"pr":n,"head":h,"base":b,"merge":m}

def verify_transfer(t,cache):
    if t is None:return None
    n=t["pr"]
    if n not in cache:cache[n]=gh(f"repos/{DEMIURGE}/pulls/{n}")
    p=cache[n]
    if p.get("number")!=n or p.get("head",{}).get("sha")!=t["head"] or p.get("base",{}).get("repo",{}).get("full_name")!=DEMIURGE:return None
    if t["base"] is not None and p["base"]["sha"]!=t["base"]:return None
    if t["merge"] is not None:
        if p.get("merged") is not True or p.get("merge_commit_sha")!=t["merge"]:return None
        g=gh(f"repos/{DEMIURGE}/git/commits/{t['merge']}")
        if [x["sha"] for x in g["parents"]]!=[p["base"]["sha"],t["head"]]:return None
    return t

def automatic_lineage(rows,docs,proposal,old_state):
    # Load the actual reviewed historical MonkeyPatcher, not the unsafe legacy stub.
    require(git_blob(MONKEY_FILE.read_bytes())=="3ca93604b92819e5107e12e8e6735787b9249899","MONKEY_CODE_PIN")
    from restored.monkey_patcher_r2_reviewed import MonkeyPatcher
    class RegistryMonkeyPatcher(MonkeyPatcher):
        """Narrow data-only extension; original runtime code patch admission unchanged."""
        def reconcile(self, source_rows):
            require(proposal["template"]=="lineage-receipt" and proposal["organ"]=="Meta Registry","MONKEY_ROUTE")
            work=copy.deepcopy(source_rows);cache={};accepted=[]
            history=self.patch_history.setdefault("registry_lineage_r13b",{})
            require(isinstance(history,dict) and len(history)<=64,"HISTORY_SCOPE")
            for prev,child in zip(work,work[1:]):
                if child["declared_parent"] is not None or child["observations"]!=["EXPLICIT_PARENT_NOT_RECORDED"]:continue
                p=verify_transfer(transfer(docs[prev["path"]]),cache)
                c=verify_transfer(transfer(docs[child["path"]]),cache)
                if p is None or c is None:continue
                basis=None
                if p["merge"] is not None and c["base"]==p["merge"] and c["pr"]!=p["pr"]:basis="TRANSFER_BASE_EQUALS_PREVIOUS_MERGE"
                elif p["pr"]==c["pr"] and p["head"]==c["head"] and p["merge"] is None and c["merge"] is not None:basis="SAME_PR_HEAD_CONFIRMED_MERGED"
                if basis is None:continue
                ident=sha({"child":child["blob"],"parent":prev["blob"],"basis":basis})
                entry={"id":ident,"child":child["path"],"parent":prev["path"],"child_blob":child["blob"],"parent_blob":prev["blob"],"basis":basis}
                if ident in history:require(history[ident]==entry,"HISTORY_DIVERGENCE")
                else:history[ident]=entry
                child["reconstructed_parent"]=prev["path"]
                child["reconstruction_basis"]="VERIFIED_GITHUB_PR_AND_GIT_ANCESTRY"
                accepted.append(entry)
            return work,accepted
    m=RegistryMonkeyPatcher(None)
    if old_state is not None:m.load_state(old_state)
    snapshot=sha(rows);before=m.save_state()
    try:
        work,accepted=m.reconcile(rows)
        require(sha(rows)==snapshot,"ORIGINAL_ROWS_MUTATED")
        after=m.save_state()
        require(len(after["patch_history"]["registry_lineage_r13b"])<=64,"HISTORY_BOUND")
    except Exception:
        m.load_state(before)
        require(m.save_state()==before,"ROLLBACK_FAILED")
        raise
    return work,accepted,after

def main():
    require(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main","MAIN_ONLY")
    head=gh(f"repos/{ROOT}/commits/main")["sha"];require(re.fullmatch("[a-f0-9]{40}",head),"HEAD")
    rows=[];seen=set();prev=None;docs={}
    for path in PATHS:
        d,b=read(path,head);docs[path]=d
        require(isinstance(d["id"],str) and isinstance(d["status"],str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}",d["date"]),"RECORD")
        parent=d.get("previous");issues=[]
        if d["id"] in seen:issues.append("DUPLICATE_ID")
        if prev is not None and parent is None:issues.append("EXPLICIT_PARENT_NOT_RECORDED")
        if parent is not None and parent!=prev:issues.append("PARENT_NOT_EXPECTED_PREDECESSOR")
        seen.add(d["id"])
        rows.append({"path":path,"id":d["id"],"date":d["date"],"status":d["status"],"blob":b,"declared_parent":parent,"observations":issues})
        prev=path
    # Original compiler chooses the task; MonkeyPatcher-derived bounded implementation acts on the real data.
    prior=None;old_state=None
    if OUT.is_file():
        old=json.loads(OUT.read_bytes());check(old)
        require(old["schema"]=="janus.rubicon.live_registry.r13a.v1","PREDECESSOR")
        prior=old["sha256"];old_state=old.get("monkey_state")
    proposal=original_rubicon(head)
    rows,accepted,monkey_state=automatic_lineage(rows,docs,proposal,old_state)
    seen_links={(x["child"],x["parent"]) for x in accepted}
    # Known repaired real records are an external historical reference, not inputs to the repair algorithm.
    supplement,sblob=read(RECONCILIATION,head)
    require(sblob==RECONCILIATION_BLOB and supplement["original_records_modified"] is False and supplement["classification"]=="POST_HOC_RECONSTRUCTED_RELATION_NOT_ORIGINAL_DECLARATION","SUPPLEMENT")
    expected={(x["child"]["path"],x["parent"]["path"]) for x in supplement["links"]}
    require(expected.issubset(seen_links) and len(expected)==2,"HISTORIC_REPLAY_MISMATCH")
    # Reuse existing central KEY planning interface; do not submit a provider request.
    gaps=[{"path":r["path"],"observations":[x for x in r["observations"] if x!="EXPLICIT_PARENT_NOT_RECORDED" or not r.get("reconstructed_parent")]} for r in rows]
    gaps=[r for r in gaps if r["observations"]]
    q=prepare_engineering_advice("RUBICON","r13a-live-registry-audit",{"registry_head":head,"gaps":gaps})
    require(q["provider_calls"]==0 and q["execution_authority"] is False,"KEY_GATE")
    report=seal({"schema":"janus.rubicon.live_registry.r13a.v1","status":"REAL_REGISTRY_AUDIT_OBSERVED","run_id":os.environ["GITHUB_RUN_ID"],"registry_head":head,"record_count":len(rows),"source_advice_receipt":"37dc0534fd0b18e035fa3ba37c816e45b9234e93b804f77f94d618f147571519","parent_observation":prior,"rows":rows,"gap_count":len(gaps),"original_missing_parent_count":sum("EXPLICIT_PARENT_NOT_RECORDED" in r["observations"] for r in rows),"reconstructed_links":len(seen_links),"reconciliation_blob":sblob,"key_request":q,"provider_calls":0,"production_authority":False,"training_eligible_count":0,"gs_delta":0,"monkeypatcher":"ORIGINAL_R2_CLASS_WITH_BOUNDED_DATA_EXTENSION","monkey_state":monkey_state,"rubicon_proposal":proposal,"autonomous_repair_receipts":accepted,"new_repair_count":len(seen_links-expected),"replayed_repair_count":len(expected),"native_weight_training":False,"external_registry_write":False,"scope":"SIX_ACTUAL_RENAISSANCE_RECORDS_BOUNDED_AUTOMATIC_RECONCILIATION"})
    OUT.parent.mkdir(parents=True,exist_ok=True);tmp=OUT.with_suffix(".tmp");tmp.write_text(json.dumps(report,sort_keys=True)+"\n");tmp.replace(OUT)
    print("RUBICON_LIVE_REGISTRY",json.dumps({k:v for k,v in report.items() if k not in ("rows","key_request")},sort_keys=True))
if __name__=="__main__":main()
