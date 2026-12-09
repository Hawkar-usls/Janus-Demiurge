"""Bounded, data-only causal evidence recovery. Main catalog is the review boundary.
No repository enrollment, remote writes, model changes, command execution or authority grants.
"""
import argparse, concurrent.futures, hashlib, json, os, re, tempfile, urllib.error, urllib.request, zipfile
from pathlib import Path
from io import BytesIO
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
CAT=ROOT/"protocol/causal_homeostasis/catalog"
STATE=ROOT/"demiurge/conductor/state/AIFC_CAUSAL_HOMEOSTASIS_R15.json"
STORE=ROOT/"demiurge/conductor/evidence/causal_homeostasis"
REPO=re.compile(r"Hawkar-usls/[A-Za-z0-9_.-]{1,100}")
ID=re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
SHA=re.compile(r"[0-9a-f]{64}")
COMMIT=re.compile(r"[0-9a-f]{40}")
PATH=re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")
LIMIT=256*1024
MAX_CATALOG=16
MAX_MEMBERS=80
MAX_TOTAL=8*1024*1024
def req(v,m):
    if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
def seal(x):return {**x,"sha256":sha(canonical(x))}
def unseal(x):
    y={k:v for k,v in x.items() if k!="sha256"};req(x.get("sha256")==sha(canonical(y)),"SEAL");return y
def strict(raw):
    def pairs(items):
        x={}
        for k,v in items:
            req(k not in x,"DUPLICATE_KEY");x[k]=v
        return x
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError("NONFINITE")))
def safe_path(p):
    return isinstance(p,str) and len(p)<=240 and PATH.fullmatch(p) and all(x not in (".","..") for x in p.split("/"))
def safe_local(base,p):
    req(safe_path(p),"PATH")
    x=base/p
    req(not any(y.is_symlink() for y in (x,*x.parents)),"SYMLINK")
    return x
def get(url,limit=LIMIT):
    req(url.startswith(("https://raw.githubusercontent.com/","https://api.github.com/")),"HOST")
    headers={"User-Agent":"JANUS-CAUSAL-HOMEOSTASIS"}
    if url.startswith("https://api.github.com/") and os.environ.get("GH_TOKEN"):
        headers["Authorization"]="Bearer "+os.environ["GH_TOKEN"]
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=10) as f:b=f.read(limit+1)
    req(0<len(b)<=limit,"SIZE")
    return b
def raw(repo,ref,path):
    req(REPO.fullmatch(repo) and safe_path(ref) and safe_path(path),"REMOTE_PATH")
    return get("https://raw.githubusercontent.com/"+repo+"/"+ref+"/"+path)
def membership():
    h=strict(get("https://api.github.com/repos/Hawkar-usls/Janus/commits/main",1024*1024))["sha"]
    req(COMMIT.fullmatch(h),"MEMBERSHIP_HEAD")
    b=raw("Hawkar-usls/Janus",h,"organism/JANUS_ORGANISM_v1.json")
    m=strict(b);req(m["schema"]=="janus.organism.v1" and m["canonical_repository"]=="Hawkar-usls/Janus","MEMBERSHIP_SCHEMA")
    rows=m["members"];req(type(rows) is dict and 0<len(rows)<=MAX_MEMBERS,"MEMBERSHIP_COUNT")
    repos={v["repo"] for v in rows.values() if v.get("class")!="PRIVATE_GATED" and isinstance(v.get("repo"),str) and REPO.fullmatch(v["repo"])}
    return h,sha(b),rows,repos
def approved_catalog(repos):
    req(not CAT.is_symlink(),"CATALOG_LINK")
    paths=sorted(CAT.glob("*.json"));req(0<len(paths)<=MAX_CATALOG,"CATALOG_COUNT")
    out={}
    for p in paths:
        req(not p.is_symlink() and p.stat().st_size<=LIMIT,"CATALOG_FILE")
        b=p.read_bytes();c=strict(b)
        req(set(c)=={"schema","id","owner","scope","source_run","authority","learning_authorized","files","replicas"},"CATALOG_FIELDS")
        i=c["id"];req(c["schema"]=="janus.causal_homeostasis.catalog.v1" and isinstance(i,str) and ID.fullmatch(i) and p.stem==i and i not in out,"CATALOG_ID")
        req(c["owner"] in repos and c["scope"]=="CANDIDATE_EVIDENCE_ONLY" and c["authority"] is False and c["learning_authorized"] is False and type(c["source_run"]) is int and c["source_run"]>0,"CATALOG_SCOPE")
        fs=c["files"];req(type(fs) is dict and set(fs)=={"original.zip","candidate-admission.json"} and all(isinstance(v,str) and SHA.fullmatch(v) for v in fs.values()),"FILES")
        rs=c["replicas"];req(type(rs) is list and 2<=len(rs)<=4,"REPLICA_COUNT")
        for v in rs:
            req(set(v)=={"repo","commit","ref","path"} and v["repo"] in repos and COMMIT.fullmatch(v["commit"]) and safe_path(v["ref"]) and safe_path(v["path"]),"REPLICA")
        req(len({v["repo"] for v in rs})==len(rs),"REPLICA_ALIAS")
        out[i]=(c,sha(b))
    return out
def verify(c,files):
    req(set(files)==set(c["files"]),"FILE_SET")
    req(all(0<len(b)<=LIMIT and sha(b)==c["files"][n] for n,b in files.items()),"PAYLOAD_HASH")
    with zipfile.ZipFile(BytesIO(files["original.zip"])) as z:
        req(z.namelist()==["candidate-admission.json"] and z.getinfo("candidate-admission.json").file_size<=LIMIT,"ZIP_LAYOUT")
        req(z.read("candidate-admission.json")==files["candidate-admission.json"],"ZIP_BINDING")
    j=strict(files["candidate-admission.json"])
    req(j["schema"]=="AIFC/causal-continuity-candidate/v1" and j["scope"]=="PROSPECTIVE_LOCAL_REPRODUCTION_ONLY" and j["scientific_status"]=="HOLD" and j["anarchy"]["authority_promotion"] is False and j["ego"]["gs_delta"]==0,"PAYLOAD_SCOPE")
def probe(c,v,live):
    try:
        ref="refs/heads/"+v["ref"] if live else v["commit"]
        fs={n:raw(v["repo"],ref,v["path"]+"/"+n) for n in c["files"]}
        verify(c,fs);return {"repo":v["repo"],"state":"VERIFIED","ref":ref},fs
    except (OSError,urllib.error.URLError) as e:
        return {"repo":v["repo"],"state":"UNKNOWN","reason":str(e)[:120]},None
    except (ValueError,KeyError,TypeError,zipfile.BadZipFile) as e:
        return {"repo":v["repo"],"state":"QUARANTINE","reason":str(e)[:120]},None
def discover(row):
    repo=row.get("repo")
    if row.get("class")=="PRIVATE_GATED" or not isinstance(repo,str) or not REPO.fullmatch(repo):return {"state":"PRIVATE_OR_UNBOUND_HOLD"}
    try:
        h=strict(get("https://api.github.com/repos/"+repo,1024*1024))["default_branch"]
        b=raw(repo,"refs/heads/"+h,".janus/causal-evidence-catalog.json")
        # Discovery only: never trust producer-supplied URLs, digests or instructions.
        return {"state":"PROPOSAL_DISCOVERED_REVIEW_REQUIRED","proposal_sha256":sha(b)}
    except urllib.error.HTTPError as e:return {"state":"CATALOG_NOT_VISIBLE" if e.code==404 else "UNKNOWN","http_status":e.code}
    except (OSError,ValueError,KeyError):return {"state":"UNKNOWN"}
def local_probe(c,root,active):
    if not active:return "UNPROVISIONED"
    try:
        p=safe_local(root,active)
        files={n:safe_local(p,n).read_bytes() for n in c["files"]}
        verify(c,files);return "VERIFIED"
    except FileNotFoundError:return "UNKNOWN"
    except (ValueError,KeyError,TypeError,zipfile.BadZipFile):return "QUARANTINE"
    except OSError:return "UNKNOWN"
def publish(c,root,generation,fs):
    verify(c,fs);p=safe_local(root,generation);req(not p.exists(),"GENERATION_EXISTS")
    p.mkdir(parents=True,exist_ok=False)
    for n,b in fs.items():safe_local(p,n).write_bytes(b)
    verify(c,{n:safe_local(p,n).read_bytes() for n in c["files"]})
def choose(c,root,previous,live,pinned,generation):
    current=local_probe(c,root,previous)
    good=[(v,fs) for v,fs in pinned if v["state"]=="VERIFIED"]
    if current=="VERIFIED":
        return {"local_before":current,"active_generation":previous,"decision":"HEALTHY_NO_WRITE"}
    if not good:return {"local_before":current,"active_generation":None,"decision":"HOLD_NO_VERIFIED_DONOR"}
    # Main-reviewed hash is the trust root; an available exact pinned donor is sufficient.
    donor,fs=good[0];publish(c,root,generation,fs)
    return {"local_before":current,"active_generation":generation,"decision":"RESTORED_NEW_GENERATION" if previous else "PROVISIONED_NEW_GENERATION","donor":donor}
def test_actual(c,live,pinned):
    fs=next((fs for v,fs in pinned if v["state"]=="VERIFIED"),None);req(fs is not None,"NO_TEST_DONOR")
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);publish(c,root,"old",fs)
        healthy=choose(c,root,"old",live,pinned,"unused")
        req(healthy["decision"]=="HEALTHY_NO_WRITE" and not (root/"unused").exists(),"HEALTHY_TEST")
        (root/"old/original.zip").write_bytes(fs["original.zip"]+b"X")
        broken=(root/"old/original.zip").read_bytes()
        repaired=choose(c,root,"old",live,pinned,"new")
        req(repaired["decision"]=="RESTORED_NEW_GENERATION" and local_probe(c,root,"new")=="VERIFIED" and (root/"old/original.zip").read_bytes()==broken,"REPAIR_TEST")
        missing=choose(c,root,"missing",live,pinned,"from-missing")
        req(missing["decision"]=="RESTORED_NEW_GENERATION" and local_probe(c,root,"from-missing")=="VERIFIED","MISSING_TEST")
        hold=choose(c,root,"missing",live,[],"forbidden")
        req(hold["decision"]=="HOLD_NO_VERIFIED_DONOR" and not (root/"forbidden").exists(),"NO_DONOR_TEST")
        try:publish(c,root,"new",fs)
        except ValueError as e:req(str(e)=="GENERATION_EXISTS","REPLAY_TEST")
        else:raise ValueError("REPLAY_ACCEPTED")
    return 5
def main():
    run=os.environ["GITHUB_RUN_ID"];attempt=os.environ["GITHUB_RUN_ATTEMPT"];req(run.isdigit() and attempt.isdigit(),"RUN")
    head,mhash,members,repos=membership();catalog=approved_catalog(repos)
    old={}
    if STATE.exists():
        req(not STATE.is_symlink() and STATE.stat().st_size<=1024*1024,"STATE_FILE")
        old=unseal(strict(STATE.read_bytes()));req(old["schema"]=="janus.causal_homeostasis.state.v1","STATE_SCHEMA")
    prev=old.get("records",{})
    removed=sorted(set(prev)-set(catalog))
    # Never silently replace a reviewed catalog or forget its old generation.
    for i,(c,h) in catalog.items():
        if i in prev:req(prev[i]["catalog_sha256"]==h,"CATALOG_REBINDING:"+i)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        discoveries=dict(zip(members,pool.map(discover,members.values())))
    enrolled={v["repo"] for c,_ in catalog.values() for v in c["replicas"]}
    for key,row in members.items():
        discoveries[key]["repo"]=row.get("repo")
        discoveries[key]["approved_replica"]=row.get("repo") in enrolled
    records={};total=0;controls=0
    for i,(c,h) in catalog.items():
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            live=list(pool.map(lambda v:probe(c,v,True),c["replicas"]))
            pinned=list(pool.map(lambda v:probe(c,v,False),c["replicas"]))
        total+=sum(sum(map(len,fs.values())) for _,fs in live+pinned if fs)
        req(total<=MAX_TOTAL,"TOTAL_BYTES")
        root=safe_local(STORE,i)
        prior=prev.get(i,{}).get("active_generation")
        gen=run+"-"+attempt
        result=choose(c,root,prior,live,pinned,gen)
        if result["active_generation"] and any(v["state"]=="VERIFIED" for v,_ in pinned):
            controls+=test_actual(c,live,pinned)
        records[i]={**result,"catalog_sha256":h,"live_replicas":[v for v,_ in live],"pinned_donors":[v for v,_ in pinned],"remote_repair":"NOT_AUTHORIZED_LOCAL_RECOVERY_ONLY"}
    for i in removed:
        records[i]={**prev[i],"decision":"HOLD_CATALOG_REMOVED","active_generation":None}
    verified=sum(bool(v["active_generation"]) for v in records.values())
    restored=sum(v["decision"]=="RESTORED_NEW_GENERATION" for v in records.values())
    coverage=sum(v["approved_replica"] for v in discoveries.values())
    report=seal({"schema":"janus.causal_homeostasis.state.v1","status":"CANDIDATE_EVIDENCE_AVAILABLE" if verified else "HOLD","state":"SCIENTIFIC_HOLD","record_count":verified,"training_eligible_count":0,"run":run,"attempt":attempt,"event":os.environ["GITHUB_EVENT_NAME"],"observed_at":datetime.now(timezone.utc).isoformat(),"membership_commit":head,"membership_sha256":mhash,"member_count":len(members),"approved_replica_member_count":coverage,"records":records,"discovery":discoveries,"recovered_count":restored,"negative_controls":controls,"authority":False,"learning_authorized":False,"dispatch_authorized":False,"gs_delta":0})
    history=safe_local(STORE,"reports/"+run+"-"+attempt+".json");req(not history.exists(),"REPORT_REPLAY");history.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(report,sort_keys=True,indent=2)+"\n";history.write_text(data)
    STATE.parent.mkdir(parents=True,exist_ok=True);STATE.write_text(data)
    print(f"CAUSAL_HOMEOSTASIS_R15 members={len(members)} approved_replica_members={coverage} active={verified} recovered={restored} controls={controls} event={os.environ['GITHUB_EVENT_NAME']}")
if __name__=="__main__":main()
