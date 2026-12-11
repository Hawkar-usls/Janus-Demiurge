"""Public organism audit and native TACHYON R3.6 operational features.
No execution dispatch, secret retrieval, private publication or model training.
"""
import datetime as dt
import json
import math
import os
import re
import statistics
import subprocess
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tools.conductor_organism_observation import gh_read, read_manifest
from janus_model.extensions import temporal_address as t
from janus_model.extensions.tachyon_memory_value import organic_observation_r36

OWNER="Hawkar-usls"
CORE=OWNER+"/Janus-Demiurge"
REG=OWNER+"/janus-meta-registry"
def read(endpoint):
    value=gh_read(endpoint)
    if value is None:raise ValueError("API_UNKNOWN")
    return value

def file(repo,path,ref):
    import base64
    x=read(f"repos/{repo}/contents/{path}?ref={ref}")
    if x.get("encoding")!="base64":raise ValueError("FILE_ENCODING")
    raw=base64.b64decode("".join(x["content"].split()),validate=True)
    if len(raw)>2_000_000:raise ValueError("FILE_BOUND")
    return json.loads(raw)
def timestamp(x):
    return dt.datetime.fromisoformat(x.replace("Z","+00:00"))

def internal_catalog():
    # Inspect the exact checked-out DEMIURGE source. Historic "active" is
    # a catalog declaration, not a current runtime observation.
    source=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if source!=os.environ.get("GITHUB_SHA"):raise ValueError("INTERNAL_SOURCE")
    p=Path("Janus-Module-Registry-Expanded-v3.2.json")
    raw=p.read_bytes()
    catalog_status="STRICT_JSON"
    try:
        historic=json.loads(raw)
    except json.JSONDecodeError:
        text=raw.decode("utf-8")
        # Legacy Python-style Unicode escapes are invalid JSON. Normalize
        # only icon strings in memory; never rewrite the historical source.
        def icon(m):
            return m[1]+re.sub(r"\\U([0-9A-Fa-f]{8})",lambda x:chr(int(x[1],16)),m[2])+m[3]
        normalized=re.sub(r'("icon"\s*:\s*")([^"\n]*)(")',icon,text)
        historic=json.loads(normalized)
        catalog_status="LEGACY_ICON_ESCAPE_NORMALIZED_IN_MEMORY"
    nodes=historic["nodes"]
    if len(nodes)!=len({n["id"] for n in nodes}):raise ValueError("CATALOG_DUPLICATE")
    files=subprocess.check_output(["git","ls-tree","-r","--name-only",source],text=True).splitlines()
    extensions=[f for f in files if re.fullmatch(r"janus_model/extensions/[^/]+\.py",f)]
    essence=json.loads(Path(".janus/essence/manifest.json").read_text())
    governor=json.loads(Path(".janus/essence/module_manifest_v13.json").read_text())
    return {"source_sha":source,"historical_catalog_sha256":hashlib.sha256(raw).hexdigest(),
        "historical_catalog_status":catalog_status,
        "historical_modules":[{"id":n["id"],"declared_status":n.get("status"),"runtime_state":None} for n in nodes],
        "native_extension_paths":extensions,
        "essence_reference":{"enabled":essence["enabled"],"activation":essence["activation"],
            "microkernels":[{"id":m["id"],"role":m["role"]} for m in essence["microkernels"]]},
        "essence_governor_reference":{"enabled":governor["enabled"],"runtime_authority":governor["runtime_authority"],"modules":governor["modules"]},
        "runtime_coverage":"UNKNOWN_PER_INTERNAL_MODULE","authority_delta":0}

def audit():
    manifest,head,mhash=read_manifest()
    organs=defaultdict(list)
    for name,v in manifest["members"].items():
        if v.get("class")!="PRIVATE_GATED" and isinstance(v.get("repo"),str):
            organs[v["repo"].lower()].append(name)
    registry_head=read(f"repos/{REG}/commits/main")["sha"]
    contour=file(REG,"agent-observatory/JANUS_CONTOUR_MANIFEST.json",registry_head)
    contour_names={x["repo"].lower() for x in contour["repositories"]}
    public={}
    complete=False
    for page in range(1,5):
        batch=read(f"users/{OWNER}/repos?type=owner&per_page=100&page={page}")
        for r in batch:
            if r.get("private") is False and re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",r.get("full_name","")):
                public[r["full_name"].lower()]=r
        if len(batch)<100:complete=True;break
    if not complete or not public:raise ValueError("PUBLIC_INVENTORY_INCOMPLETE")
    def probe(r):
        repo=r["full_name"];key=repo.lower()
        row={"repository":repo,"membership":"CANONICAL" if key in organs else "CONTOUR" if key in contour_names else "UNCLASSIFIED_PUBLIC",
             "organ_ids":organs.get(key,[]),"archived":r.get("archived"),"fork":r.get("fork"),
             "default_branch":r.get("default_branch"),"head_sha":None,"recent_run_ids":[],
             "observed_active_runs":None,"observed_recent_runs":None,"observed_recent_successes":None,
             "observed_recent_failures":None,"observed_recent_completed":None,
             "median_completed_wall_seconds":None,"active_run_ids":[],"active_run_coverage":"UNKNOWN","recent_coverage":"UNKNOWN"}
        try:
            branch=r["default_branch"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}",branch):raise ValueError("BRANCH")
            row["head_sha"]=read(f"repos/{repo}/commits/{branch}")["sha"]
        except Exception:pass
        try:
            v=read(f"repos/{repo}/actions/runs?per_page=10")
            recent=v["workflow_runs"]
            done=[x for x in recent if x.get("status")=="completed"]
            durations=[]
            for x in done:
                try:
                    seconds=(timestamp(x["updated_at"])-timestamp(x["run_started_at"])).total_seconds()
                    if 0<=seconds<=86400*30:durations.append(seconds)
                except (ValueError,KeyError,TypeError):pass
            row.update(observed_recent_runs=len(recent),observed_recent_successes=sum(x.get("conclusion")=="success" for x in done),
                observed_recent_failures=sum(x.get("conclusion")=="failure" for x in done),observed_recent_completed=len(done),
                median_completed_wall_seconds=statistics.median(durations) if durations else None,
                recent_run_ids=[x["id"] for x in recent],recent_coverage="LATEST_10_SAMPLE")
        except Exception:pass
        try:
            v=read(f"repos/{repo}/actions/runs?status=in_progress&per_page=100")
            active=[x for x in v["workflow_runs"] if x.get("status")=="in_progress"]
            row.update(observed_active_runs=len(active),active_run_ids=[x["id"] for x in active],
                active_run_coverage="OBSERVED_COMPLETE" if v["total_count"]<=len(v["workflow_runs"]) else "PARTIAL")
        except Exception:pass
        return row
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(probe,sorted(public.values(),key=lambda x:x["full_name"].lower())))
    core_head=next(r["head_sha"] for r in rows if r["repository"]==CORE)
    if not core_head:raise ValueError("CORE_HEAD")
    s=file(CORE,"janus_model/state/JANUS_MODEL_STATE.json",core_head)
    w=file(CORE,"janus_model/state/JANUS_WEIGHT_TELEMETRY.json",core_head)
    sm=file(CORE,"scout_swarm/state/SCOUT_SWARM_STATUS-v1.json",core_head)
    native={k:s.get(k) for k in ("attempt_count","promotion_count","rejection_count","checkpoint_sha256")}
    native["parameter_count"]=w.get("parameter_count") if w.get("checkpoint_sha256")==s.get("checkpoint_sha256") else None
    hist=s.get("history",[])
    last=hist[-1] if hist else {}
    native["last_paired_exam"]={k:last.get(k) for k in ("run_id","status","incumbent_eval_loss","candidate_eval_loss","incumbent_anchor_eval_loss","candidate_anchor_eval_loss")}
    scout={k:sm.get(k) for k in ("run_id","updated_at_utc","agents_expected","agents_snapshot_observed","agents_model_synthesis_ok","agent_ascent_status")}
    scout["currently_training_agents"]=None
    scout["scope"]="COMMITTED_SCOUT_REPORT_NOT_LIVE_NEURAL_CONCURRENCY"
    missing=[{"organ_id":i,"reason":"PUBLIC_REPO_NOT_OBSERVED"} for key,ids in organs.items() if key not in public for i in ids]
    return t.seal({"schema":"janus.organic.execution.audit.r36.v1","scope":"PUBLIC_REPOSITORY_METADATA_ONLY",
       "observed_utc":dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
       "source_run":os.environ.get("GITHUB_RUN_ID"),"source_commit":os.environ.get("GITHUB_SHA"),
       "manifest_commit":head,"manifest_sha256":mhash,"contour_commit":registry_head,
       "canonical_roles_total":len(manifest["members"]),"private_gated_roles":sum(v.get("class")=="PRIVATE_GATED" for v in manifest["members"].values()),
       "canonical_roles_missing":missing,"repositories":rows,"native_training":native,"scout_observation":scout,
       "internal_catalog":internal_catalog(),"training_admission":False,"authority_delta":0})

if __name__=="__main__":
    root=Path(os.environ["RUNNER_TEMP"])/"organic-r36";root.mkdir(exist_ok=True)
    d=audit();f=organic_observation_r36(d)
    for name,value in (("audit.json",d),("tachyon-features.json",f)):
        (root/name).write_text(json.dumps(value,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    rows=d["repositories"]
    print("R36_AUDIT",json.dumps({"public":len(rows),"canonical":sum(r["membership"]=="CANONICAL" for r in rows),
       "contour_only":sum(r["membership"]=="CONTOUR" for r in rows),"unclassified_public":sum(r["membership"]=="UNCLASSIFIED_PUBLIC" for r in rows),
       "canonical_roles":d["canonical_roles_total"],"private_gated_roles":d["private_gated_roles"],
       "missing_roles":d["canonical_roles_missing"],"head_unknown":sum(r["head_sha"] is None for r in rows),
       "active_unknown":sum(r["active_run_coverage"]!="OBSERVED_COMPLETE" for r in rows),
       "recent_unknown":sum(r["recent_coverage"]=="UNKNOWN" for r in rows),
       "active_runs_observed":sum(r["observed_active_runs"] or 0 for r in rows),
       "active_repositories":[{"repo":r["repository"],"runs":r["active_run_ids"]} for r in rows if r["active_run_ids"]],
       "native_training":d["native_training"],"scout":d["scout_observation"],"audit_sha":d["sha256"]}))
    ic=d["internal_catalog"]
    print("R36_INTERNAL_CATALOG",json.dumps({"source_sha":ic["source_sha"],"historical_modules":len(ic["historical_modules"]),"catalog_status":ic["historical_catalog_status"],"native_extensions":len(ic["native_extension_paths"]),"essence_reference_enabled":ic["essence_reference"]["enabled"],"essence_governor_enabled":ic["essence_governor_reference"]["enabled"],"runtime_coverage":ic["runtime_coverage"]}))
    print("R36_TACHYON",json.dumps({"rows":len(f["rows"]),"features":f["feature_names"],"receipt_sha":f["sha256"],"prediction_status":f["prediction_status"]}))
