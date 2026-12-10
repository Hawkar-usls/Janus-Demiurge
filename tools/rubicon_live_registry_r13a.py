"""Read current real Meta Registry history from the existing Conductor cycle.
No fabricated defects, external inference, registry mutation, or authority grant.
"""
import base64,hashlib,json,os,re,subprocess
from pathlib import Path
from tools.beacon_external_receiver import seal,check,sha
from tools.key_external_ai_egress import prepare_engineering_advice
ROOT="Hawkar-usls/janus-meta-registry"
PATHS=("data/RENAISSANCE_R1_TRANSFER_001.json","data/RENAISSANCE_R2_TRANSFER_002.json","data/RENAISSANCE_R2_TRANSFER_002_FINAL.json","data/RENAISSANCE_R3_R4_TRANSFER_003.json","data/RENAISSANCE_R5_LIVE_INTEGRATION_004.json","data/RENAISSANCE_R6_FUNCTIONAL_ADMISSION_005.json")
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
    require(path in PATHS or path==RECONCILIATION,"PATH_SCOPE")
    d=gh(f"repos/{ROOT}/contents/{path}?ref={head}")
    raw=base64.b64decode("".join(d["content"].split()),validate=True)
    b=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    require(d["path"]==path and d["sha"]==b and len(raw)<=100000,"BLOB_BINDING")
    return json.loads(raw),b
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
    # Resolve only exact missing links using immutable supplement plus actual GitHub PR ancestry.
    supplement,sblob=read(RECONCILIATION,head)
    require(sblob==RECONCILIATION_BLOB and supplement["original_records_modified"] is False and supplement["classification"]=="POST_HOC_RECONSTRUCTED_RELATION_NOT_ORIGINAL_DECLARATION","SUPPLEMENT")
    a,b,c=PATHS[:3]
    pr1=gh(f"repos/{DEMIURGE}/pulls/832")
    pr2=gh(f"repos/{DEMIURGE}/pulls/833")
    old=docs[a]["candidate"];middle=docs[b]["transfer"];final=docs[c]
    require(pr1["merged"] is True and pr1["merge_commit_sha"]==old["merge_commit"] and pr1["head"]["sha"]==old["transfer_head"],"R1_PR")
    require(pr2["merged"] is True and pr2["base"]["sha"]==middle["base"]==old["merge_commit"] and pr2["head"]["sha"]==middle["head"]==final["transfer_head"] and middle["pr"]==final["transfer_pr"]==833 and pr2["merge_commit_sha"]==final["merge_commit"],"R2_PR")
    merged=gh(f"repos/{DEMIURGE}/git/commits/{final['merge_commit']}")
    require([x["sha"] for x in merged["parents"]]==[middle["base"],middle["head"]],"R2_GIT_ANCESTRY")
    bypath={r["path"]:r for r in rows}
    require(len(supplement["links"])==2,"LINK_COUNT")
    expected={(b,a),(c,b)};seen_links=set()
    for link in supplement["links"]:
        child,parent=link["child"]["path"],link["parent"]["path"]
        require((child,parent) in expected and (child,parent) not in seen_links,"LINK_SCOPE")
        require(bypath[child]["blob"]==link["child"]["blob"] and bypath[parent]["blob"]==link["parent"]["blob"],"LINK_BLOBS")
        require(bypath[child]["declared_parent"] is None and "EXPLICIT_PARENT_NOT_RECORDED" in bypath[child]["observations"],"LINK_ORIGINAL")
        bypath[child]["reconstructed_parent"]=parent
        bypath[child]["reconstruction_basis"]="VERIFIED_GITHUB_PR_AND_GIT_ANCESTRY"
        seen_links.add((child,parent))
    require(seen_links==expected,"LINK_COVERAGE")
    # Reuse existing central KEY planning interface; do not submit a provider request.
    gaps=[{"path":r["path"],"observations":[x for x in r["observations"] if x!="EXPLICIT_PARENT_NOT_RECORDED" or not r.get("reconstructed_parent")]} for r in rows]
    gaps=[r for r in gaps if r["observations"]]
    q=prepare_engineering_advice("RUBICON","r13a-live-registry-audit",{"registry_head":head,"gaps":gaps})
    require(q["provider_calls"]==0 and q["execution_authority"] is False,"KEY_GATE")
    prior=None
    if OUT.is_file():
        old=json.loads(OUT.read_bytes());check(old)
        require(old["schema"]=="janus.rubicon.live_registry.r13a.v1","PREDECESSOR")
        prior=old["sha256"]
    report=seal({"schema":"janus.rubicon.live_registry.r13a.v1","status":"REAL_REGISTRY_AUDIT_OBSERVED","run_id":os.environ["GITHUB_RUN_ID"],"registry_head":head,"record_count":len(rows),"source_advice_receipt":"37dc0534fd0b18e035fa3ba37c816e45b9234e93b804f77f94d618f147571519","parent_observation":prior,"rows":rows,"gap_count":len(gaps),"original_missing_parent_count":sum("EXPLICIT_PARENT_NOT_RECORDED" in r["observations"] for r in rows),"reconstructed_links":len(seen_links),"reconciliation_blob":sblob,"key_request":q,"provider_calls":0,"production_authority":False,"training_eligible_count":0,"gs_delta":0,"monkeypatcher":"HOLD_UNREVIEWED_TARGET","scope":"SIX_ACTUAL_RENAISSANCE_RECORDS_NOT_FULL_REGISTRY"})
    OUT.parent.mkdir(parents=True,exist_ok=True);tmp=OUT.with_suffix(".tmp");tmp.write_text(json.dumps(report,sort_keys=True)+"\n");tmp.replace(OUT)
    print("RUBICON_LIVE_REGISTRY",json.dumps({k:v for k,v in report.items() if k not in ("rows","key_request")},sort_keys=True))
if __name__=="__main__":main()
