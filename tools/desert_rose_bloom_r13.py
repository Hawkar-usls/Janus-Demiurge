"""DESERT ROSE R1.3 — prospective evidence acquisition pilot; no dispatch or promotion."""
from __future__ import annotations
import hashlib,json,math,sys,time
from pathlib import Path
from urllib.parse import quote
from tools.conductor_organism_observation import gh_read
from tools.desert_rose_r12 import SCHEMA, WORKFLOW
from tools.conductor_living_readme_r11 import valid_sha, REPO

BUDGET=3
PLAN="janus.desert_rose.bloom_plan.v1"
RESULT="janus.desert_rose.bloom_result.v1"
def seal(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def make_plan(report):
    if report.get("schema")!=SCHEMA or any(report.get(k)!=0 for k in ("authority_delta","dispatch_count","write_count","external_ai_calls","gs_delta")):
        raise ValueError("R12_AUTHORITY_OR_SCHEMA")
    rows=report["repositories"]
    if not isinstance(rows,list) or len(rows)>100: raise ValueError("R12_SIZE")
    degree={}
    for e in report["edges"]:
        for r in (e["from"],e["to"]):degree[r]=degree.get(r,0)+1
    candidates=[]
    seen=set()
    for r in rows:
        repo,head=r["repository"],r["head_sha"]
        if not REPO.fullmatch(repo) or not valid_sha(head):raise ValueError("REPOSITORY_OR_HEAD")
        for name in r["workflows"] if r["workflow_inventory_known"] else []:
            if not WORKFLOW.fullmatch(name):raise ValueError("WORKFLOW")
            if name in r["exact_head_ci"]:continue
            ident=seal([repo,head,name])
            if ident in seen:continue
            seen.add(ident)
            mapped=[c for c in r["declared_claims"].values() if c["workflow"]==name]
            claim_weight=3 if any(c["declared_status"]=="WORKING" for c in mapped) else 2 if mapped else 1
            centrality=min(5,degree.get(repo,0))
            # Fixed heuristic, not calibrated probabilities or learned value.
            score=claim_weight*4+centrality
            candidates.append({"id":ident,"repository":repo,"head_sha":head,"workflow":name,
              "question":"EXACT_HEAD_CI_OBSERVATION_MISSING","claim_weight":claim_weight,
              "declared_edge_degree_capped":centrality,"estimated_requests":1,
              "priority_score":score,"forecast_resolvable_probability":None})
    candidates=sorted(candidates,key=lambda c:(c["repository"],c["workflow"],c["head_sha"]))
    ranked=sorted(candidates,key=lambda c:(-c["priority_score"],c["id"]))
    a=[x["id"] for x in ranked[:BUDGET]]
    b=[x["id"] for x in candidates[:BUDGET]]
    chosen=set(a+b)
    p={"schema":PLAN,"source_sha256":seal(report),"manifest_sha":report["manifest_sha"],
       "candidate_count":len(candidates),"candidate_pool_sha256":seal(candidates),
       "selected":[c for c in candidates if c["id"] in chosen],"ranked_ids":a,"fifo_ids":b,
       "per_arm_budget":BUDGET,"max_unique_queries":2*BUDGET,"metric":"new exact-revision completed CI observation per request; not intellectual utility",
       "interfaces":{"TACHYON":"HEURISTIC_FORECAST_NOT_NATIVE","AGAPE":"HEURISTIC_CLAIM_WEIGHT_NOT_NATIVE",
         "FLOW":"FIXED_BUDGET_NOT_NATIVE","AUTODIDACT":"OUTCOME_CANDIDATES_ONLY_NOT_TRAINING"},
       "authority_delta":0,"dispatch_count":0,"paid_allowed":False,"external_ai_calls":0}
    return dict(p,plan_sha256=seal(p))

def observe(c,read):
    repo,head,wf=c["repository"],c["head_sha"],c["workflow"]
    if not REPO.fullmatch(repo) or not valid_sha(head) or not WORKFLOW.fullmatch(wf):raise ValueError("TARGET")
    if c["id"]!=seal([repo,head,wf]):raise ValueError("IDENTITY")
    endpoint=f"repos/{repo}/actions/workflows/{quote(wf,safe='')}/runs?head_sha={head}&per_page=10"
    t=time.monotonic_ns()
    # Existing read-only GitHub API transport. A failed lookup is UNKNOWN.
    raw=read(endpoint)
    elapsed=time.monotonic_ns()-t
    eligible=[]
    malformed_entries=False
    response_valid=isinstance(raw,dict) and isinstance(raw.get("workflow_runs"),list)
    if response_valid:
        for r in raw["workflow_runs"]:
            if not isinstance(r,dict):
                malformed_entries=True
                continue
            owner=r.get("head_repository")
            if not isinstance(owner,dict) or not isinstance(owner.get("full_name"),str):
                malformed_entries=True
                continue
            if (r.get("head_sha")==head and r.get("path")==".github/workflows/"+wf
                and owner["full_name"].lower()==repo.lower()
                and r.get("status")=="completed" and type(r.get("id")) is int and r["id"]>0
                and r.get("conclusion") in ("success","failure","cancelled","timed_out","skipped","neutral","action_required")):
                eligible.append(r)
    best=max(eligible,key=lambda r:(str(r.get("updated_at","")),r["id"]),default=None)
    return {"id":c["id"],"state":"NEW_CI_OBSERVATION" if best else "UNKNOWN",
            "lookup_state":"EXACT_MATCH" if best else "BOUNDED_NO_MATCH" if response_valid and not malformed_entries else "UNKNOWN_TRANSPORT_OR_RESPONSE",
            "resolved":int(best is not None),"run_id":best["id"] if best else None,
            "conclusion":best["conclusion"] if best else None,"requests":1,"elapsed_ns":elapsed,
            "runtime_attested":False,"intellectual_utility":None}

def evaluate(report,p,read=gh_read):
    if p!=make_plan(report):raise ValueError("PLAN_OR_SOURCE_CHANGED")
    selected=p["selected"]
    if len(selected)>2*BUDGET:raise ValueError("BUDGET")
    outcomes={c["id"]:observe(c,read) for c in selected}
    def metrics(ids):
        return {"n":len(ids),"resolved":sum(outcomes[i]["resolved"] for i in ids),
                "requests":sum(outcomes[i]["requests"] for i in ids),
                "resolved_per_request":sum(outcomes[i]["resolved"] for i in ids)/len(ids) if ids else None}
    ranked,fifo=metrics(p["ranked_ids"]),metrics(p["fifo_ids"])
    # Reused overlap is counted once physically, once in each equal-budget arm.
    # Do not manufacture gain if arms overlap or pilot lacks independent evidence.
    return {"schema":RESULT,"status":"MEASURED_METADATA_PROXY_ONLY" if selected else "HOLD_NO_CANDIDATES",
        "plan_sha256":p["plan_sha256"],"source_sha256":p["source_sha256"],"ranked":ranked,"fifo":fifo,
        "shared_queries":len(set(p["ranked_ids"])&set(p["fifo_ids"])),"actual_queries":len(outcomes),
        "outcomes":[outcomes[i] for i in sorted(outcomes)],
        "autodidact_candidates":[{"candidate_id":i,"precommitted_plan_sha256":p["plan_sha256"],
          "observed_resolution":o["resolved"],"run_id":o["run_id"],"label_scope":"CI_METADATA_RETRIEVAL_ONLY",
          "training_admitted":False} for i,o in sorted(outcomes.items()) if o["resolved"]],
        "independent_exam":False,"native_models_called":False,"training_rows_admitted":0,"weights_changed":False,
        "authority_delta":0,"dispatch_count":0,"write_count":0,"external_ai_calls":0,"gs_delta":0,
        "paid_allowed":False,"intellectual_gain":"HOLD"}

def self_test():
    repo="Hawkar-usls/Janus-Demiurge";h="a"*40
    row={"repository":repo,"head_sha":h,"workflow_inventory_known":True,"workflows":["a.yml","b.yml","c.yml","z.yml"],"declared_claims":{"x":{"workflow":"z.yml","declared_status":"WORKING"}},"exact_head_ci":{}}
    r={"schema":SCHEMA,"manifest_sha":h,"repositories":[row],"edges":[],"authority_delta":0,"dispatch_count":0,"write_count":0,"external_ai_calls":0,"gs_delta":0}
    p=make_plan(r); assert len(p["selected"])<=6
    assert next(c for c in p["selected"] if c["workflow"]=="z.yml")["id"]==p["ranked_ids"][0]
    calls=[]
    def mock(endpoint):
        calls.append(endpoint); wf=endpoint.split("/workflows/")[1].split("/runs?")[0]
        return {"workflow_runs":[{"id":7,"head_sha":"b"*40,"path":".github/workflows/"+wf,"head_repository":{"full_name":repo},"status":"completed","conclusion":"success"},{"id":8,"head_sha":h,"path":".github/workflows/"+wf,"head_repository":{"full_name":repo},"status":"completed","conclusion":"failure"}]}
    o=evaluate(r,p,mock)
    assert len(calls)==o["actual_queries"]<=6 and o["ranked"]["resolved"]==3 and o["gs_delta"]==0
    assert all(x["run_id"]==8 and not x["runtime_attested"] for x in o["outcomes"])
    unavailable=evaluate(r,p,lambda e:None)
    assert unavailable["ranked"]["resolved"]==0
    assert all(x["lookup_state"]=="UNKNOWN_TRANSPORT_OR_RESPONSE" for x in unavailable["outcomes"])
    empty=evaluate(r,p,lambda e:{"workflow_runs":[]})
    assert all(x["lookup_state"]=="BOUNDED_NO_MATCH" for x in empty["outcomes"])
    def malformed(endpoint):
        valid=mock(endpoint)["workflow_runs"][-1]
        return {"workflow_runs":[None,dict(valid,head_repository=None),dict(valid,head_repository=[]),dict(valid,head_repository={"full_name":123}),valid]}
    corrupt=evaluate(r,p,lambda e:{"workflow_runs":[None,{"head_repository":None}]})
    assert all(x["lookup_state"]=="UNKNOWN_TRANSPORT_OR_RESPONSE" for x in corrupt["outcomes"])
    recovered=evaluate(r,p,malformed)
    assert all(x["lookup_state"]=="EXACT_MATCH" and x["run_id"]==8 for x in recovered["outcomes"])
    try:evaluate(r,dict(p,max_unique_queries=100),mock)
    except ValueError:pass
    else:raise AssertionError("TAMPER_ACCEPTED")
    print("DESERT_ROSE_R13_CONTROLS=PASS")

def save(path,x):Path(path).write_text(json.dumps(x,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:self_test()
    elif len(sys.argv)==4 and sys.argv[1]=="plan":
        p=make_plan(json.loads(Path(sys.argv[2]).read_text()));save(sys.argv[3],p)
        print("DESERT_ROSE_R13_PRECOMMIT",p["plan_sha256"],p["candidate_count"],flush=True)
    elif len(sys.argv)==5 and sys.argv[1]=="evaluate":
        o=evaluate(json.loads(Path(sys.argv[2]).read_text()),json.loads(Path(sys.argv[3]).read_text()));save(sys.argv[4],o)
        print("DESERT_ROSE_R13_OUTCOME",json.dumps({k:o[k] for k in ("status","ranked","fifo","actual_queries","shared_queries","intellectual_gain")},sort_keys=True),flush=True)
    else:raise SystemExit("expected plan/evaluate or --self-test")
