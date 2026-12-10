"""DESERT ROSE R1.2: evidence-bound documentation homeostasis, read only."""
from __future__ import annotations
import base64, hashlib, json, re, sys
from datetime import datetime, timezone, date
from pathlib import Path
from tools.conductor_organism_observation import gh_read, read_manifest
from tools.conductor_living_readme_r11 import valid_sha, REPO

SCHEMA="janus.desert_rose.homeostasis.v1"
WORKFLOW=re.compile(r"[A-Za-z0-9_.-]{1,150}\.ya?ml")
CLAIM=re.compile(r"[A-Za-z0-9_.-]{1,80}")
STALE_DAYS=30
MAX=262144
CULTURE="https://github.com/Hawkar-usls/janus-meta-registry/blob/58ca4830ec9e2e25fd4e1cd69d253cd507dac9d3/data/JANUS-DESERT-ROSE-CULTURAL-GENESIS-2026-12-10-v1.0.json"

def digest(raw): return hashlib.sha256(raw).hexdigest()

def file_bytes(repo,path,sha,read):
    obj=read(f"repos/{repo}/contents/{path}?ref={sha}")
    if not isinstance(obj,dict) or obj.get("encoding")!="base64" or not valid_sha(obj.get("sha")): return None
    try:
        raw=base64.b64decode("".join(obj["content"].split()),validate=True)
        if len(raw)>MAX: return None
        alg=hashlib.sha1 if len(obj["sha"])==40 else hashlib.sha256
        return raw if alg(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==obj["sha"] else None
    except (ValueError,TypeError,KeyError,AttributeError): return None

def obj(raw):
    try:
        x=json.loads(raw)
        return x if isinstance(x,dict) else None
    except (TypeError,ValueError): return None

def inspect(repo,sha,readme,project,contract,workflows,runs,today):
    findings=[]
    def add(mechanism,code,subject,state="REVIEW_REQUIRED"):
        findings.append(dict(mechanism=mechanism,code=code,subject=subject,state=state))
    if readme is None: add("DESERT","README_UNOBSERVED","README.md","UNKNOWN")
    try:
        age=(today-date.fromisoformat((project or {}).get("last_reviewed"))).days
        if age<0: add("TIME","FUTURE_REVIEW_DATE","PROJECT_STATUS.json","UNKNOWN")
        elif age>STALE_DAYS: add("TIME","STALE_DECLARED_REVIEW","PROJECT_STATUS.json")
    except (TypeError,ValueError): add("DESERT","REVIEW_DATE_UNKNOWN","PROJECT_STATUS.json","UNKNOWN")
    if workflows is None: add("DESERT","WORKFLOW_INVENTORY_UNKNOWN","workflows","UNKNOWN")
    names=set(workflows or [])
    results={}
    for r in runs:
        if not isinstance(r,dict) or r.get("head_sha")!=sha or r.get("status")!="completed": continue
        name=str(r.get("path","")).removeprefix(".github/workflows/")
        rid=r.get("id")
        if not WORKFLOW.fullmatch(name) or type(rid) is not int or rid<=0: continue
        state=r.get("conclusion")
        if state not in ("success","failure","cancelled","timed_out","skipped","neutral","action_required"): continue
        # Actual timestamps/attempts are required before treating CI as a
        # fresh observation; no runtime claim is ever promoted by this audit.
        try:
            at=datetime.fromisoformat(r["updated_at"].replace("Z","+00:00"))
            if at.tzinfo is None or at.date()>today: continue
        except (KeyError,TypeError,ValueError,AttributeError): continue
        if name not in results or (r["updated_at"],rid)>(results[name]["updated_at"],results[name]["id"]):
            results[name]={"id":rid,"conclusion":state,"updated_at":r["updated_at"]}
    for name,r in sorted(results.items()):
        if r["conclusion"] in ("failure","timed_out"):
            add("MIRAGE","EXACT_REVISION_CI_FAILURE",name)
    declared={}
    entries=contract.get("claims") if isinstance(contract,dict) and contract.get("schema")=="janus.desert_rose.claims.v1" and contract.get("repository")==repo else None
    if not isinstance(entries,list) or len(entries)>100:
        add("VEIL","CLAIM_CONTRACT_UNAVAILABLE","claims","UNKNOWN")
        entries=[]
    for c in entries:
        if not isinstance(c,dict): raise ValueError("INVALID_CLAIM")
        cid,wf,state=c.get("id"),c.get("workflow"),c.get("declared_status")
        if not isinstance(cid,str) or not CLAIM.fullmatch(cid) or cid in declared or not isinstance(wf,str) or not WORKFLOW.fullmatch(wf) or state not in ("DECLARED","WORKING","EXPERIMENTAL","HOLD"): raise ValueError("INVALID_CLAIM")
        declared[cid]={"workflow":wf,"declared_status":state}
        if readme is not None and ("<!-- JANUS-CLAIM:"+cid+" -->").encode() not in readme:
            add("GARDEN","CLAIM_MARKER_MISSING",cid)
        if workflows is not None and wf not in names:
            add("MIRAGE","DECLARED_WORKFLOW_ABSENT",cid)
        elif state=="WORKING":
            obs=results.get(wf)
            if obs and obs["conclusion"] in ("failure","timed_out"):
                add("MIRAGE","WORKING_CLAIM_CI_CONTRADICTION",cid)
            else:
                add("DUET","RUNTIME_WITNESS_REQUIRED",cid,"UNKNOWN")
    for name in sorted(names-{c["workflow"] for c in declared.values()}):
        if readme is not None and (".github/workflows/"+name).encode() not in readme:
            add("ROSE","UNDOCUMENTED_WORKFLOW_SURFACE",name,"CANDIDATE_ONLY")
    return {"repository":repo,"head_sha":sha,"readme_sha256":digest(readme) if readme is not None else None,
            "workflow_inventory_known":workflows is not None,"workflows":sorted(names),
            "declared_claims":declared,"exact_head_ci":results,"findings":findings,"capability_attestation":"UNKNOWN"}

def collect(report,queue,manifest,manifest_sha,read=gh_read,today=None):
    today=today or datetime.now(timezone.utc).date()
    if report.get("schema")!="janus.demiurge.conductor_organism_observation.v2" or queue.get("schema")!="janus.living_readme.conductor_proposals.v1": raise ValueError("SCHEMA")
    if report.get("authority_delta")!=0 or queue.get("authority_delta")!=0 or queue.get("write_count")!=0 or report.get("dispatch_count")!=0: raise ValueError("AUTHORITY")
    if report.get("manifest_sha")!=manifest_sha or queue.get("manifest_sha")!=manifest_sha: raise ValueError("MANIFEST_DRIFT")
    if queue.get("observation_sha256")!=digest(json.dumps(report,sort_keys=True,separators=(",",":")).encode()): raise ValueError("OBSERVATION_BINDING")
    members=manifest["members"]
    eligible={k:v["repo"] for k,v in members.items() if isinstance(v,dict) and v.get("class")!="PRIVATE_GATED" and isinstance(v.get("repo"),str) and REPO.fullmatch(v["repo"])}
    by_repo={v["repository"]:v for v in report["organs"].values() if isinstance(v,dict) and v.get("repository") in eligible.values()}
    rows=[]
    seen=set()
    for q in queue["proposals"]:
        repo=q.get("repository")
        sha=q.get("target_sha")
        if repo not in eligible.values() or not valid_sha(sha) or not q.get("readme_sha256"): continue
        if repo in seen: raise ValueError("DUPLICATE_REPOSITORY")
        seen.add(repo)
        meta=read("repos/"+repo)
        if not isinstance(meta,dict) or meta.get("private") is not False or meta.get("fork") is not False or meta.get("archived") is not False or meta.get("full_name","").lower()!=repo.lower(): continue
        raw=file_bytes(repo,"README.md",sha,read)
        if raw is not None and digest(raw)!=q["readme_sha256"]: raw=None
        project=obj(file_bytes(repo,"PROJECT_STATUS.json",sha,read))
        contract=obj(file_bytes(repo,".janus/DESERT_ROSE_CLAIMS.json",sha,read))
        paths=read(f"repos/{repo}/contents/.github/workflows?ref={sha}")
        names=None
        if isinstance(paths,list) and len(paths)<1000 and all(isinstance(p,dict) for p in paths):
            names=[p["name"] for p in paths if p.get("type")=="file" and isinstance(p.get("name"),str) and WORKFLOW.fullmatch(p["name"])]
        runs=by_repo.get(repo,{}).get("observation",{}).get("runs",[])
        try: rows.append(inspect(repo,sha,raw,project,contract,names,runs,today))
        except ValueError: rows.append({"repository":repo,"head_sha":sha,"workflow_inventory_known":False,"workflows":[],"declared_claims":{},"exact_head_ci":{},"capability_attestation":"UNKNOWN","findings":[{"mechanism":"VEIL","code":"INVALID_CLAIM_CONTRACT","subject":"claims","state":"UNKNOWN"}]})
    observed={r["repository"] for r in rows}
    edges=set()
    for f in manifest.get("flows",[]):
        if not isinstance(f,dict): continue
        src=f.get("from")
        for dst in f.get("to",[]) if isinstance(f.get("to"),list) else []:
            if src in eligible and dst in eligible and eligible[src] in observed and eligible[dst] in observed:
                edges.add((eligible[src],eligible[dst]))
    candidates=[{"repository":r["repository"],"head_sha":r["head_sha"],"finding":f,"admission":"NOT_ADMITTED"} for r in rows for f in r["findings"] if f["state"]=="REVIEW_REQUIRED"]
    return {"schema":SCHEMA,"observed_at_utc":datetime.now(timezone.utc).isoformat(),
            "manifest_sha":manifest_sha,"culture_source":CULTURE,
            "observation_sha256":queue["observation_sha256"],
            "repositories":rows,"coverage":{"canonical_public":len(set(eligible.values())),"inspected":len(rows)},
            "rain":{"unique_exact_revision_ci_observations":sum(len(r["exact_head_ci"]) for r in rows),"independent_runtime_receipts_admitted":0},
            "edges":[{"from":a,"to":b,"delivery":"UNKNOWN"} for a,b in sorted(edges)],
            "eden":{"state":"NO_VERIFIED_BASELINE","findings":[]},
            "garden":{"review_candidates":candidates[:100],"total":len(candidates),"automatic_publication":False},
            "authority_delta":0,"dispatch_count":0,"write_count":0,"external_ai_calls":0,"gs_delta":0}

def compare(current,previous):
    # Pure comparison; caller must separately authenticate previous artifact.
    # No promotion, rollback, or claim of independently verified regression.
    if previous.get("schema")!=SCHEMA or previous.get("authority_delta")!=0: raise ValueError("BASELINE_SCHEMA")
    old={r["repository"]:r for r in previous["repositories"]}
    out=[]
    for r in current["repositories"]:
        p=old.get(r["repository"])
        if p and p["workflow_inventory_known"] and r["workflow_inventory_known"]:
            for n in sorted(set(p["workflows"])-set(r["workflows"])):
                out.append({"code":"WORKFLOW_REMOVED_CANDIDATE","repository":r["repository"],"subject":n})
    # Only compare edges when both censuses cover their entire declared public denominator.
    if all(x["coverage"]["inspected"]==x["coverage"]["canonical_public"] for x in (current,previous)):
        before={(e["from"],e["to"]) for e in previous["edges"]}
        after={(e["from"],e["to"]) for e in current["edges"]}
        for a,b in sorted(before-after): out.append({"code":"DECLARED_EDGE_REMOVED_CANDIDATE","from":a,"to":b})
    return {"state":"COMPARISON_ONLY_BASELINE_AUTHENTICATION_REQUIRED","findings":out}

def self_test():
    repo="Hawkar-usls/Janus-Demiurge"; h="a"*40
    now=date(2026,12,10)
    c={"schema":"janus.desert_rose.claims.v1","repository":repo,"claims":[{"id":"voice","workflow":"voice.yml","declared_status":"WORKING"}]}
    r=inspect(repo,h,b"# README",{"last_reviewed":"2026-01-01"},c,["voice.yml","new.yml"],
      [{"head_sha":h,"path":".github/workflows/voice.yml","id":1,"status":"completed","conclusion":"failure","updated_at":"2026-12-10T00:00:00Z"},
       {"head_sha":"b"*40,"path":".github/workflows/voice.yml","id":2,"status":"completed","conclusion":"success","updated_at":"2026-12-10T00:00:00Z"}],now)
    codes={f["code"] for f in r["findings"]}
    assert {"STALE_DECLARED_REVIEW","WORKING_CLAIM_CI_CONTRADICTION","UNDOCUMENTED_WORKFLOW_SURFACE","CLAIM_MARKER_MISSING"}<=codes
    assert r["exact_head_ci"]["voice.yml"]["id"]==1 and r["capability_attestation"]=="UNKNOWN"
    u=inspect(repo,h,None,None,None,None,[],now)
    assert all(f["state"]=="UNKNOWN" for f in u["findings"])
    p={"schema":SCHEMA,"authority_delta":0,"repositories":[r],"edges":[],"coverage":{"inspected":1,"canonical_public":1}}
    n=dict(p,repositories=[dict(r,workflows=["voice.yml"])])
    assert compare(n,p)["findings"][0]["subject"]=="new.yml"
    assert compare(dict(n,repositories=[dict(r,workflow_inventory_known=False)]),p)["findings"]==[]
    print("DESERT_ROSE_R12_NEGATIVE_CONTROLS=PASS")

if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]: self_test()
    else:
        if len(sys.argv)!=4: raise SystemExit("expected observation, queue, output")
        report=json.loads(Path(sys.argv[1]).read_text())
        queue=json.loads(Path(sys.argv[2]).read_text())
        manifest,sha,_=read_manifest()
        out=collect(report,queue,manifest,sha)
        Path(sys.argv[3]).write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
        print("DESERT_ROSE_R12_READ_ONLY",out["coverage"])
