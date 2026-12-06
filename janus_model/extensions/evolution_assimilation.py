"""Bounded, data-only recovery of reported successes; no execution authority."""
import argparse,collections,hashlib,json,os,re,time,urllib.request,urllib.error
from pathlib import Path
from janus_model.extensions import evolution_homeostasis as h
SCHEMA="janus.evolution.assimilation.v1"
REPO=re.compile(r"Hawkar-usls/[A-Za-z0-9_.-]+",re.I)
SHA=re.compile(r"[a-f0-9]{40}")
LIMIT=64
def repo_name(v):return v.lower() if isinstance(v,str) and REPO.fullmatch(v) else None
def number(v):return int(v) if (type(v) is int or isinstance(v,str) and v.isdigit() and len(v)<=15) and 0<int(v)<10**15 else None
def refs(record):
    s=record.get("source");s=s if isinstance(s,dict) else {}
    repo=repo_name(s.get("repository")) or repo_name(s.get("repo")) or repo_name(record.get("repository"))
    repos={repo} if repo else set();out={"pulls":set(),"actions/runs":set()};heads=set()
    for d in (record,s):
        for k in ("head","commit","head_sha"):
            v=d.get(k)
            if isinstance(v,str) and SHA.fullmatch(v):heads.add(v)
        for key,kind,route in (("pr","pulls","pull"),("pull_request","pulls","pull"),("run","actions/runs","actions/runs"),("exam","actions/runs","actions/runs"),("workflow_run","actions/runs","actions/runs")):
            v=d.get(key);n=number(v)
            if n and repo:out[kind].add((repo,n))
            elif isinstance(v,str):
                m=re.fullmatch(r"https://github\.com/(Hawkar-usls/[A-Za-z0-9_.-]+)/"+route+r"/([0-9]{1,15})/?",v,re.I)
                if m and number(m[2]):
                    r=m[1].lower();repos.add(r);out[kind].add((r,int(m[2])))
    return {"repos":sorted(repos),"prs":sorted(out["pulls"]),"runs":sorted(out["actions/runs"]),"heads":sorted(heads)}
def member_map(m):
    if m.get("schema")!="janus.organism.v1" or m.get("organism_id")!="JANUS_FEDERATED_ORGANISM":raise ValueError("MANIFEST")
    return {v["repo"].lower():{"key":k,"repo":v["repo"],"role":v["role"]} for k,v in m["members"].items() if repo_name(v.get("repo"))}
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
class Evidence:
    def __init__(self,organs,cache=None):
        self.organs=organs;self.cache=dict(cache or {});self.calls=0;self.now=int(time.time())
    def get(self,repo,kind,n):
        if repo not in self.organs or kind not in ("pulls","actions/runs") or not number(n):return {"status":"UNSUPPORTED_REFERENCE"}
        key=f"{repo}:{kind}:{n}";old=self.cache.get(key)
        if old and self.now-old.get("checked_at",0)<21600:return old
        if self.calls>=LIMIT:return {"status":"DEFERRED_BUDGET"}
        self.calls+=1
        url="https://api.github.com/repos/"+self.organs[repo]["repo"]+"/"+kind+"/"+str(n)
        req=urllib.request.Request(url,headers={"Accept":"application/vnd.github+json","Authorization":"Bearer "+os.environ["GH_TOKEN"],"User-Agent":"janus-assimilation"})
        try:
            with urllib.request.build_opener(NoRedirect()).open(req,timeout=6) as res:raw=res.read(2000001)
            if len(raw)>2000000:raise ValueError("SIZE")
            x=json.loads(raw)
            if kind=="pulls":
                if x.get("number")!=n or x.get("base",{}).get("repo",{}).get("full_name","").lower()!=repo:raise ValueError("BINDING")
                y={"status":"OBSERVED","number":n,"merged":x.get("merged") is True,"base":x["base"]["ref"],"head":x["head"]["sha"],"merge_commit":x.get("merge_commit_sha"),"state":x.get("state")}
            else:
                if x.get("id")!=n or x.get("repository",{}).get("full_name","").lower()!=repo:raise ValueError("BINDING")
                y={"status":"OBSERVED","id":n,"conclusion":x.get("conclusion"),"head":x.get("head_sha"),"event":x.get("event")}
            y.update(checked_at=self.now,response_sha256=hashlib.sha256(raw).hexdigest())
        except (OSError,ValueError,KeyError,TypeError,urllib.error.URLError):
            y={"status":"EVIDENCE_UNAVAILABLE","checked_at":self.now}
        self.cache[key]=y;return y
def classify(row,ref,organs,prs,runs):
    mapped=sorted({organs[r]["key"] for r in ref["repos"] if r in organs})
    heads=ref["heads"]
    merged=[p for p in prs if p.get("status")=="OBSERVED" and p.get("merged") and p.get("base")=="main" and p.get("head") in heads]
    unmerged=[p for p in prs if p.get("status")=="OBSERVED" and not p.get("merged") and p.get("head") in heads]
    success=[r for r in runs if r.get("status")=="OBSERVED" and r.get("conclusion")=="success" and r.get("head") in heads]
    if row["lane"] in ("MODEL_NATIVE_GATE_REQUIRED","NATIVE_AUDIT_REVIEW"):lane,status="NATIVE_ADMISSION","HOLD_CURRENT_NATIVE_GATE"
    elif merged:lane,status="ENGINEERING_RUNTIME_REVIEW","CODE_MERGE_VERIFIED_RUNTIME_UNKNOWN"
    elif unmerged:lane,status="ENGINEERING_INTEGRATION","UNMERGED_EXACT_HEAD"
    elif success:lane,status="EVIDENCE_REVIEW","EXAM_VERIFIED_APPLICATION_UNKNOWN"
    elif mapped:lane,status="ORGAN_EVIDENCE_REVIEW","ORGAN_MAPPED_EVIDENCE_INCOMPLETE"
    else:lane,status="PROVENANCE_RECOVERY","ORGAN_UNRESOLVED"
    return {"organs":mapped,"lane":lane,"status":status,"exact_merge_count":len(merged),"exact_successful_run_count":len(success),"runtime_use":"UNKNOWN","activation_authority":False,"blocker":"CURRENT_RUNTIME_RECEIPT_REQUIRED" if mapped else "TYPED_ORGAN_BINDING_REQUIRED"}
def collect(root,obs,organs,evidence,old=None):
    old=old or {};previous=old.get("entries",{});entries={};todo=[]
    for path,row in obs["rows"].items():
        if not row["reported_positive"]:continue
        raw=(root/path).read_bytes()
        if hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()!=row["blob"]:raise ValueError("BLOB_CHANGED")
        ref=refs(json.loads(raw));ident=path+"@"+row["blob"]
        priority={"MODEL_NATIVE_GATE_REQUIRED":100,"NATIVE_AUDIT_REVIEW":95,"ENGINEERING_INTEGRATION_REVIEW":90}.get(row["lane"],50)
        last=previous.get(ident,{}).get("checked_at",0)
        todo.append((last,-priority,path,ident,row,ref))
    for last,priority,path,ident,row,ref in sorted(todo):
        prs=[evidence.get(r,"pulls",n) for r,n in ref["prs"]]
        runs=[evidence.get(r,"actions/runs",n) for r,n in ref["runs"]]
        result=classify(row,ref,organs,prs,runs)
        entries[ident]={"path":path,"blob":row["blob"],"id":row["id"],"reported_status":row["status"],"reference":ref,"pr_evidence":prs,"run_evidence":runs,"priority":-priority,"checked_at":max([last]+[x.get("checked_at",0) for x in prs+runs]),**result}
    retired=dict(old.get("retired",{}));retired.update({k:v for k,v in previous.items() if k not in entries})
    if len(entries)+len(retired)>12000 or len(evidence.cache)>12000:raise ValueError("ARCHIVE_CAP")
    summary={"registry_head":obs["registry_head"],"scanned":len(obs["files"]),"positive_processed":len(entries),"parse_holds":len(obs["errors"]),"mapped":sum(bool(v["organs"]) for v in entries.values()),"unresolved":sum(not v["organs"] for v in entries.values()),"verified_exact_merge":sum(v["exact_merge_count"]>0 for v in entries.values()),"verified_exact_run":sum(v["exact_successful_run_count"]>0 for v in entries.values()),"runtime_application_verified":0,"request_count":evidence.calls,"deferred":sum(any(x.get("status") in ("DEFERRED_BUDGET","EVIDENCE_UNAVAILABLE") for x in v["pr_evidence"]+v["run_evidence"]) for v in entries.values()),"statuses":dict(collections.Counter(v["status"] for v in entries.values())),"lanes":dict(collections.Counter(v["lane"] for v in entries.values())),"organs":dict(collections.Counter(k for v in entries.values() for k in v["organs"])),"retired":len(retired),"activation_authority":False}
    return h.seal({"schema":SCHEMA,"summary":summary,"entries":entries,"retired":retired,"cache":evidence.cache})
def main():
    p=argparse.ArgumentParser();p.add_argument("--registry",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--previous",type=Path);a=p.parse_args()
    old=json.loads(a.previous.read_text()) if a.previous and a.previous.exists() else None
    if old and (old.get("schema")!=SCHEMA or not h.verify(old)):raise ValueError("PREVIOUS")
    organs=member_map(json.loads(a.manifest.read_text()));obs=h.scan(a.registry)
    state=collect(a.registry,obs,organs,Evidence(organs,old.get("cache") if old else None),old)
    a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp");tmp.write_bytes(h.canonical(state)+b"\n");os.replace(tmp,a.out)
    print("EVOLUTION_ASSIMILATION="+h.canonical({"seal":state["sha256"],"manifest_sha256":hashlib.sha256(a.manifest.read_bytes()).hexdigest(),"public_organs":len(organs),**state["summary"]}).decode(),flush=True)
if __name__=="__main__":main()
