"""R1.4A: discriminate source availability, cost and utility without inventing probabilities."""
from __future__ import annotations
import json,sys,re,hashlib,os,base64
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
from urllib.parse import quote
from tools.conductor_organism_observation import gh_read
from tools.conductor_resource_economy_r36b6 import timed
from tools.beacon_external_receiver import check
from tools.desert_rose_bloom_r13 import make_plan,seal
from tools.conductor_living_readme_r11 import valid_sha,REPO
from tools.desert_rose_r12 import WORKFLOW

AGAPE_REPO="Hawkar-usls/Janus-AGAPE"
AGAPE_REF="7a2ecab03c6933276a313b9f2ccbf71012da4bf41b3ed7a1c56148a5799f6e56"
AGAPE_BLOB="322a609217f678ae69c5e93d38f58e711441f45c965157bf8322369a4f5608c5"
LIMIT=3
CONCLUSIONS={"success","failure","cancelled","timed_out","skipped","neutral","action_required","stale","startup_failure"}

def prepare_agape(path):
    r=gh_read(f"repos/{AGAPE_REPO}/contents/agape/conductor.py?ref={AGAPE_REF}")
    if not isinstance(r,dict) or r.get("sha")!=AGAPE_BLOB or r.get("encoding")!="base64":
        raise ValueError("AGAPE_SOURCE_UNAVAILABLE")
    raw=base64.b64decode("".join(r["content"].split()),validate=True)
    if len(raw)>32768 or hashlib.sha256(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=AGAPE_BLOB:
        raise ValueError("AGAPE_SOURCE_DRIFT")
    Path(path).write_bytes(raw)

def read_agape(path):
    # A single reviewed, immutable original source; never import mutable remote code.
    import importlib.util
    p=Path(path)
    raw=p.read_bytes()
    if hashlib.sha256(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=AGAPE_BLOB:
        raise ValueError("AGAPE_SOURCE_DRIFT")
    spec=importlib.util.spec_from_file_location("janus_original_agape_advisory",p)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def make_fertile_plan(r12,obs,agape):
    prior=make_plan(r12)
    if r12.get("observation_sha256")!=seal(obs) or r12.get("manifest_sha")!=obs.get("manifest_sha"):
        raise ValueError("OBSERVATION_BINDING")
    key=obs["resource_routing_r36b4"]
    check(key)
    if any(key.get(k)!=0 for k in ("provider_calls","paid_budget","authority_delta","dispatch_count")):
        raise ValueError("KEY_AUTHORITY")
    historical={}
    for organ in obs["organs"].values():
        repo=organ.get("repository")
        if not isinstance(repo,str) or not REPO.fullmatch(repo) or organ.get("class")=="PRIVATE_GATED":continue
        for run in organ.get("observation",{}).get("runs",[]):
            wf=str(run.get("path","")).removeprefix(".github/workflows/")
            rid=run.get("id");h=run.get("head_sha")
            if not WORKFLOW.fullmatch(wf) or type(rid) is not int or rid<=0 or not valid_sha(h) or run.get("status")!="completed" or run.get("conclusion") not in CONCLUSIONS:continue
            k=(repo,wf)
            if k not in historical or rid>historical[k]["run_id"]:
                historical[k]={"run_id":rid,"head_sha":h,"conclusion":run["conclusion"]}
    candidates=[]
    for r in r12["repositories"]:
        repo,head=r["repository"],r["head_sha"]
        if not REPO.fullmatch(repo) or not valid_sha(head):raise ValueError("TARGET")
        if not r["workflow_inventory_known"]:continue
        for wf in r["workflows"]:
            if not WORKFLOW.fullmatch(wf) or wf in r["exact_head_ci"]:continue
            prev=historical.get((repo,wf))
            if not prev or prev["head_sha"]==head:continue
            claims=[c for c in r["declared_claims"].values() if c["workflow"]==wf]
            ident=seal([repo,head,wf])
            value="DECLARED_WORKING_CLAIM_REVIEW" if any(c["declared_status"]=="WORKING" for c in claims) else "WORKFLOW_EVIDENCE_GAP"
            candidates.append({"id":ident,"repository":repo,"head_sha":head,"workflow":wf,
              "value_class":value,"historical_control":prev,"availability_probability":None,
              "availability_basis":"HISTORICAL_RUN_KNOWN_CURRENT_REVISION_UNVERIFIED",
              "estimated_requests":3})
    candidates.sort(key=lambda x:(x["value_class"]!="DECLARED_WORKING_CLAIM_REVIEW",x["id"]))
    chosen=[];repos=set()
    for c in candidates:
        if c["repository"] in repos:continue
        repos.add(c["repository"]);chosen.append(c)
        if len(chosen)==LIMIT:break
    advisory=[]
    for c in chosen:
        p={"schema":agape.SCHEMA,"proposal_id":c["id"],**{k:None for k in agape.FIELDS},
           "affected_parties_reviewed":None,"stop_requested":False}
        a=agape.route(p)
        if a["authority_delta"]!=0 or a["execution_permitted"] is not False or a["external_effect_permitted"] is not False:
            raise ValueError("AGAPE_AUTHORITY")
        advisory.append(a)
    p={"schema":"janus.desert_rose.fertile_plan.v1","source_sha256":seal(r12),"observation_sha256":seal(obs),
       "bloom_pool_sha256":prior["candidate_pool_sha256"],"key_feedback_sha256":key["sha256"],
       "candidate_count":len(candidates),"selected":chosen,"agape_original_advisories":advisory,
       "agape_blob":AGAPE_BLOB,"query_limit":3*LIMIT,"probability_status":"UNKNOWN_NO_CALIBRATED_NATIVE_FORECAST",
       "flow_policy":"BOUNDED_PROBE_SWITCH_DEFER","authority_delta":0,"paid_budget":0}
    return dict(p,plan_sha256=seal(p))

def get(endpoint):
    # Only generated GitHub GET paths; never arbitrary URLs or external AI.
    token=os.environ.get("GH_TOKEN","")
    headers={"Accept":"application/vnd.github+json","User-Agent":"JANUS-DESERT-ROSE-R14A"}
    if token:headers["Authorization"]="Bearer "+token
    try:
        with urlopen(Request("https://api.github.com/"+endpoint,headers=headers),timeout=15) as r:
            raw=r.read(2_000_001)
            if len(raw)>2_000_000:return "RESPONSE_BOUND",None
            return "HTTP_200",json.loads(raw)
    except HTTPError as e:return "HTTP_"+str(e.code),None
    except (URLError,TimeoutError,OSError,ValueError):return "TRANSPORT_OR_PARSE_UNKNOWN",None

def matches(run,c,head):
    return (isinstance(run,dict) and type(run.get("id")) is int and run["id"]>0
        and run.get("head_sha")==head and run.get("path")==".github/workflows/"+c["workflow"]
        and isinstance(run.get("head_repository"),dict)
        and run["head_repository"].get("full_name","").lower()==c["repository"].lower()
        and run.get("status")=="completed" and run.get("conclusion") in CONCLUSIONS)

def examine(c,read):
    repo,head,wf=c["repository"],c["head_sha"],c["workflow"]
    old=c["historical_control"]
    prefix=f"repos/{repo}/actions/"
    endpoints=(("historical_control",prefix+"runs/"+str(old["run_id"])),
       ("workflow_exact_head",prefix+"workflows/"+quote(wf,safe="")+"/runs?head_sha="+head+"&per_page=10"),
       ("repository_exact_head",prefix+"runs?head_sha="+head+"&per_page=100"))
    out=[]
    for label,url in endpoints:
        (status,raw),cost=timed(lambda:read(url))
        if label=="historical_control":
            matched=matches(raw,c,old["head_sha"]) and raw["id"]==old["run_id"] and raw["conclusion"]==old["conclusion"]
            state="HISTORICAL_REVERIFIED" if matched else "UNKNOWN"
            count=int(matched)
        else:
            rows=raw.get("workflow_runs") if isinstance(raw,dict) else None
            if status!="HTTP_200" or not isinstance(rows,list):state="UNKNOWN";count=None
            else:
                ids={r["id"] for r in rows if matches(r,c,head)}
                count=len(ids);state="EXACT_HEAD_OBSERVED" if ids else "NO_MATCH_IN_RETURNED_WINDOW"
        out.append({"route":label,"transport":status,"state":state,"matches":count,"wall_ns":cost["wall_ns"],"cpu_ns":cost["cpu_ns"]})
    a,b=out[1:]
    action="USE_EXACT_EVIDENCE" if any(x["state"]=="EXACT_HEAD_OBSERVED" for x in (a,b)) else "DEFER_CURRENT_CLAIM"
    return {"candidate_id":c["id"],"repository":repo,"workflow":wf,"head_sha":head,
            "routes":out,"flow_action":action,"utility_label":None,"availability_probability":None}

def evaluate(r12,obs,agape,p,read=get):
    if p!=make_fertile_plan(r12,obs,agape):raise ValueError("PLAN_CHANGED")
    if len(p["selected"])>LIMIT:raise ValueError("BUDGET")
    rows=[examine(c,read) for c in p["selected"]]
    return {"schema":"janus.desert_rose.fertile_result.v1","plan_sha256":p["plan_sha256"],
       "status":"MEASURED_ROUTE_DIAGNOSTICS" if rows else "HOLD_NO_MATCHED_HISTORICAL_CONTROLS",
       "rows":rows,"actual_requests":3*len(rows),
       "historical_controls_reverified":sum(r["routes"][0]["state"]=="HISTORICAL_REVERIFIED" for r in rows),
       "exact_head_resolutions":sum(r["flow_action"]=="USE_EXACT_EVIDENCE" for r in rows),
       "native_agape_advisory_called":True,"native_key_timing_called":True,
       "native_tachyon_forecast_called":False,"native_flow_runtime_called":False,
       "training_rows_admitted":0,"weights_changed":False,"authority_delta":0,
       "external_ai_calls":0,"paid_budget":0,"gs_delta":0,"intellectual_gain":"HOLD"}

def self_test():
    repo="Hawkar-usls/Janus-Demiurge";h="a"*40;old="b"*40
    c={"id":"x","repository":repo,"head_sha":h,"workflow":"a.yml","historical_control":{"run_id":7,"head_sha":old,"conclusion":"success"}}
    run={"id":7,"head_sha":old,"path":".github/workflows/a.yml","head_repository":{"full_name":repo},"status":"completed","conclusion":"success"}
    def read(url):
        if url.endswith("/7"):return "HTTP_200",run
        if "/workflows/" in url:return "HTTP_403",None
        return "HTTP_200",{"workflow_runs":[run]}
    o=examine(c,read)
    assert o["routes"][0]["state"]=="HISTORICAL_REVERIFIED" and o["routes"][1]["state"]=="UNKNOWN"
    assert o["routes"][2]["state"]=="NO_MATCH_IN_RETURNED_WINDOW" and o["flow_action"]=="DEFER_CURRENT_CLAIM"
    def second(url):
        return ("HTTP_200",run) if url.endswith("/7") else ("HTTP_200",{"workflow_runs":[dict(run,id=8,head_sha=h)]})
    assert examine(c,second)["flow_action"]=="USE_EXACT_EVIDENCE"
    print("DESERT_ROSE_R14A_CONTROLS=PASS")

def load(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:self_test()
    elif len(sys.argv)==3 and sys.argv[1]=="prepare-agape":prepare_agape(sys.argv[2])
    elif len(sys.argv)==6 and sys.argv[1]=="plan":
        p=make_fertile_plan(load(sys.argv[2]),load(sys.argv[3]),read_agape(sys.argv[4]));save(sys.argv[5],p)
        print("FERTILE_GROUND_PRECOMMIT",p["plan_sha256"],p["candidate_count"],flush=True)
    elif len(sys.argv)==7 and sys.argv[1]=="evaluate":
        o=evaluate(load(sys.argv[2]),load(sys.argv[3]),read_agape(sys.argv[4]),load(sys.argv[5]));save(sys.argv[6],o)
        print("FERTILE_GROUND_RESULT",json.dumps({k:o[k] for k in ("status","actual_requests","historical_controls_reverified","exact_head_resolutions","rows")},sort_keys=True),flush=True)
    else:raise SystemExit("expected prepare-agape/plan/evaluate or --self-test")
