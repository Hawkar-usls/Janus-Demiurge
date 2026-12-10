"""ROOTS R1.4B: append-only candidate memory, route scope and utility separated."""
import json,sys,os,hashlib,base64
from pathlib import Path
from datetime import datetime,timezone
from tools.conductor_organism_observation import gh_read
from tools.desert_rose_bloom_r13 import seal
from tools.conductor_living_readme_r11 import valid_sha,REPO
from tools.desert_rose_r12 import WORKFLOW
SEED_REF="7a7eb752f1cfe24827fa6a9c18b8da82cbadb5ff"
SEED_PATH="data/desert-rose/roots/GENERATION-0001-R14A-48651166350.json"
META="Hawkar-usls/janus-meta-registry"
ROUTES={"historical_control","workflow_exact_head","repository_exact_head"}
STATES={"HISTORICAL_REVERIFIED","UNKNOWN","EXACT_HEAD_OBSERVED","NO_MATCH_IN_RETURNED_WINDOW"}
def read_seed():
    o=gh_read(f"repos/{META}/contents/{SEED_PATH}?ref={SEED_REF}")
    if not isinstance(o,dict) or o.get("encoding")!="base64":raise ValueError("SEED_UNAVAILABLE")
    b=base64.b64decode("".join(o["content"].split()),validate=True)
    if len(b)>131072 or hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=o.get("sha"):raise ValueError("SEED_BLOB")
    v=json.loads(b)
    if v.get("schema")!="janus.desert_rose.roots.generation.v1" or v.get("generation")!=1 or v.get("parent") is not None or v.get("source",{}).get("run")!=48651166350 or v.get("authority_delta")!=0:raise ValueError("SEED_CONTRACT")
    return v
def rows(run,observations,plan=None):
    out=[]
    for r in observations:
        if not REPO.fullmatch(r["repository"]) or not valid_sha(r["head_sha"]) or not WORKFLOW.fullmatch(r["workflow"]):raise ValueError("TARGET")
        if {x["route"] for x in r["routes"]}!=ROUTES or len(r["routes"])!=3:raise ValueError("ROUTES")
        if plan is not None:
            c=plan.get(r["candidate_id"])
            if not c or any(c[k]!=r[k] for k in ("repository","head_sha","workflow")):raise ValueError("PLAN_IDENTITY")
        for x in r["routes"]:
            if x["state"] not in STATES or type(x["wall_ns"]) is not int or x["wall_ns"]<0 or type(x["cpu_ns"]) is not int or x["cpu_ns"]<0:raise ValueError("ROUTE_STATE")
            if x["state"]=="HISTORICAL_REVERIFIED" and x["route"]!="historical_control":raise ValueError("HISTORY_SCOPE")
            if x["state"]=="EXACT_HEAD_OBSERVED" and x["route"]=="historical_control":raise ValueError("EXACT_SCOPE")
            if x["state"]!="UNKNOWN" and x["transport"]!="HTTP_200":raise ValueError("TRANSPORT")
            ident=seal([run,r["candidate_id"],x["route"]])
            out.append({"id":ident,"source_run":run,"candidate_id":r["candidate_id"],"repository":r["repository"],"head_sha":r["head_sha"],"workflow":r["workflow"],**{k:x[k] for k in ("route","transport","state","matches","wall_ns","cpu_ns")},"knowledge_utility":None,"availability_probability":None,"training_admitted":False})
    if len({x["id"] for x in out})!=len(out):raise ValueError("DUPLICATE")
    return out
def aggregate(events):
    out={}
    for x in events:
        # Do not conflate historical lookup and exact-revision lookup.
        k=x["repository"]+"|"+x["route"]
        o=out.setdefault(k,{"attempts":0,"transport_ok":0,"observed_matches":0,"bounded_no_match":0,"unknown":0,"wall_ns_total":0})
        o["attempts"]+=1;o["transport_ok"]+=int(x["transport"]=="HTTP_200")
        o["observed_matches"]+=int(x["state"] in ("HISTORICAL_REVERIFIED","EXACT_HEAD_OBSERVED"))
        o["bounded_no_match"]+=int(x["state"]=="NO_MATCH_IN_RETURNED_WINDOW")
        o["unknown"]+=int(x["state"]=="UNKNOWN");o["wall_ns_total"]+=x["wall_ns"]
    return out
def accumulate(seed,plan,result,run):
    if result.get("schema")!="janus.desert_rose.fertile_result.v1" or result.get("plan_sha256")!=plan.get("plan_sha256") or seal({k:v for k,v in plan.items() if k!="plan_sha256"})!=plan["plan_sha256"]:raise ValueError("PLAN")
    if any(result.get(k)!=0 for k in ("authority_delta","paid_budget","external_ai_calls","gs_delta","training_rows_admitted")):raise ValueError("AUTHORITY")
    prior=seed["source"]["run"]
    if type(run) is not int or run<=prior:raise ValueError("REPLAY_OR_OLD_RUN")
    selected={x["id"]:x for x in plan["selected"]}
    if len(selected)!=len(plan["selected"]) or {x["candidate_id"] for x in result["rows"]}!=set(selected):raise ValueError("RESULT_COVERAGE")
    a=rows(prior,seed["rows"]);b=rows(run,result["rows"],selected)
    if result["actual_requests"]!=len(b) or len(b)>9:raise ValueError("BUDGET")
    allrows=a+b
    return {"schema":"janus.desert_rose.roots.candidate_generation.v1","generation":2,"parent_registry_commit":SEED_REF,"parent_sha256":seal(seed),"run_id":run,"plan_sha256":plan["plan_sha256"],"result_sha256":seal(result),"observed_at_utc":datetime.now(timezone.utc).isoformat(),"events":allrows,"route_summary":aggregate(allrows),"knowledge_value_labels":0,"calibrated_probabilities":0,"training_rows_admitted":0,"native_nimb_restore":"HOLD","authority_delta":0,"external_ai_calls":0,"gs_delta":0,"publication":"CANDIDATE_ARTIFACT_ONLY"}
def self_test():
    r={"repository":"Hawkar-usls/Janus-Demiurge","head_sha":"a"*40,"workflow":"a.yml","candidate_id":"x","routes":[{"route":route,"transport":"HTTP_200","state":"HISTORICAL_REVERIFIED" if route=="historical_control" else "NO_MATCH_IN_RETURNED_WINDOW","matches":1 if route=="historical_control" else 0,"wall_ns":3,"cpu_ns":1} for route in sorted(ROUTES)]}
    a=rows(1,[r]);assert len(a)==3 and all(x["knowledge_utility"] is None for x in a)
    s=aggregate(a);assert sum(x["observed_matches"] for x in s.values())==1 and sum(x["bounded_no_match"] for x in s.values())==2
    try:rows(1,[r,r])
    except ValueError:pass
    else:raise AssertionError("REPLAY")
    print("DESERT_ROSE_ROOTS_CONTROLS=PASS")
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:self_test()
    elif len(sys.argv)==4:
        seed=read_seed();p=json.loads(Path(sys.argv[1]).read_text());r=json.loads(Path(sys.argv[2]).read_text())
        x=accumulate(seed,p,r,int(os.environ["GITHUB_RUN_ID"]));Path(sys.argv[3]).write_text(json.dumps(x,sort_keys=True,indent=2)+"\n")
        print("DESERT_ROSE_ROOTS_CANDIDATE",len(x["events"]),x["parent_sha256"])
    else:raise SystemExit("plan result output")
