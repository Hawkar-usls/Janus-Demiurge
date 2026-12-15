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
def new_events(plan,result,run,prior):
    if result.get("schema")!="janus.desert_rose.fertile_result.v1" or result.get("plan_sha256")!=plan.get("plan_sha256") or seal({k:v for k,v in plan.items() if k!="plan_sha256"})!=plan["plan_sha256"]:raise ValueError("PLAN")
    if any(type(result.get(k)) is not int or result[k]!=0 for k in ("authority_delta","paid_budget","external_ai_calls","gs_delta","training_rows_admitted")):raise ValueError("AUTHORITY")
    if type(run) is not int or run<=prior:raise ValueError("REPLAY_OR_OLD_RUN")
    selected={x["id"]:x for x in plan["selected"]}
    if len(selected)!=len(plan["selected"]) or {x["candidate_id"] for x in result["rows"]}!=set(selected):raise ValueError("RESULT_COVERAGE")
    b=rows(run,result["rows"],selected)
    if type(result["actual_requests"]) is not int or result["actual_requests"]!=len(b) or len(b)>9:raise ValueError("BUDGET")
    return b

def candidate(generation,parent_digest,plan,result,run,events):
    if len(events)>10000 or len({x["id"] for x in events})!=len(events):raise ValueError("EVENT_LIMIT_OR_REPLAY")
    return {"schema":"janus.desert_rose.roots.candidate_generation.v1","generation":generation,"parent_sha256":parent_digest,"run_id":run,"plan_sha256":plan["plan_sha256"],"result_sha256":seal(result),"observed_at_utc":datetime.now(timezone.utc).isoformat(),"events":events,"route_summary":aggregate(events),"knowledge_value_labels":0,"calibrated_probabilities":0,"training_rows_admitted":0,"native_nimb_restore":"HOLD","authority_delta":0,"external_ai_calls":0,"gs_delta":0,"publication":"CANDIDATE_ARTIFACT_ONLY"}

def accumulate(seed,plan,result,run):
    prior=seed["source"]["run"]
    events=rows(prior,seed["rows"])+new_events(plan,result,run,prior)
    return dict(candidate(2,seal(seed),plan,result,run,events),parent_registry_commit=SEED_REF)

def extend_candidate(parent,expected_parent_digest,plan,result,run):
    # Digest must be supplied by a separately verified receipt, not computed
    # from the supplied candidate by the caller of this command.
    # This validates candidate continuity only; it does not grant NIMB admission.
    if not isinstance(expected_parent_digest,str) or len(expected_parent_digest)!=64 or seal(parent)!=expected_parent_digest:raise ValueError("PARENT_DIGEST")
    if parent.get("schema")!="janus.desert_rose.roots.candidate_generation.v1" or type(parent.get("generation")) is not int or parent["generation"]<2 or type(parent.get("run_id")) is not int or parent["run_id"]<=0 or parent.get("publication")!="CANDIDATE_ARTIFACT_ONLY":raise ValueError("PARENT_CONTRACT")
    if any(type(parent.get(k)) is not int or parent[k]!=0 for k in ("knowledge_value_labels","calibrated_probabilities","training_rows_admitted","authority_delta","external_ai_calls","gs_delta")):raise ValueError("PARENT_AUTHORITY")
    events=parent["events"]
    if not isinstance(events,list) or not events or len(events)>10000:raise ValueError("PARENT_EVENTS")
    groups={}
    for e in events:
        if type(e.get("source_run")) is not int or not 0<e["source_run"]<=parent["run_id"]:raise ValueError("PARENT_RUN")
        k=(e["source_run"],e["candidate_id"],e["repository"],e["head_sha"],e["workflow"])
        groups.setdefault(k,[]).append(e)
    for (r,c,repo,h,w),xs in groups.items():
        # Reconstruct with the original route/target/state validation.
        rebuilt=rows(r,[{"candidate_id":c,"repository":repo,"head_sha":h,"workflow":w,"routes":xs}])
        if rebuilt!=xs:raise ValueError("PARENT_EVENT_BINDING")
    if len({e["id"] for e in events})!=len(events) or aggregate(events)!=parent.get("route_summary"):raise ValueError("PARENT_SUMMARY_OR_DUPLICATE")
    fresh=new_events(plan,result,run,parent["run_id"])
    if not fresh:raise ValueError("NO_NEW_OBSERVATION")
    return candidate(parent["generation"]+1,expected_parent_digest,plan,result,run,events+fresh)

# Fixed, previously observed GitHub artifact for a bounded heredity pilot.
# This is a source-pinned candidate restore, not native NIMB admission.
PILOT_RUN=48660255647
PILOT_ARTIFACT=16462498382
PILOT_HEAD="c3c0a75adfadc4916d76f4d22455b85cf35c20d1"
PILOT_ARCHIVE="612e6c88e5a648b32a0c7f0cdd25457df3c728213755b4f1af9014a15e85db26"
PILOT_REPO="Hawkar-usls/Janus-Demiurge"
EXACT_ROUTES=("workflow_exact_head","repository_exact_head")

def restore_pilot():
    import io,subprocess,zipfile
    endpoint=f"repos/{PILOT_REPO}/actions/artifacts/{PILOT_ARTIFACT}"
    meta=gh_read(endpoint)
    if not isinstance(meta,dict) or meta.get("id")!=PILOT_ARTIFACT or meta.get("expired") is not False or meta.get("digest")!="sha256:"+PILOT_ARCHIVE:raise ValueError("PILOT_ARTIFACT_METADATA")
    run=meta.get("workflow_run")
    if not isinstance(run,dict) or run.get("id")!=PILOT_RUN or run.get("head_sha")!=PILOT_HEAD or meta.get("size_in_bytes")!=2807:raise ValueError("PILOT_RUN_BINDING")
    proc=subprocess.run(["gh","api","--method","GET",endpoint+"/zip"],capture_output=True,timeout=30,check=True)
    raw=proc.stdout
    if len(raw)>65536 or hashlib.sha256(raw).hexdigest()!=PILOT_ARCHIVE:raise ValueError("PILOT_ARCHIVE_DIGEST")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        items=z.infolist()
        if len(items)!=1 or items[0].filename!="DESERT_ROSE_ROOTS_GENERATION.json" or not 0<items[0].file_size<=131072:raise ValueError("PILOT_ZIP_LAYOUT")
        parent=json.loads(z.read(items[0]))
    if parent.get("generation")!=2 or parent.get("run_id")!=PILOT_RUN or parent.get("parent_sha256")!="b97352f1fb9960c2f9c9a2bf053e1734f8c24769f3e9b5787fbb315a2cd5cc3f":raise ValueError("PILOT_PARENT_BINDING")
    return parent

def memory_plan(parent,plan,run):
    if type(run) is not int or run<=parent["run_id"] or seal({k:v for k,v in plan.items() if k!="plan_sha256"})!=plan["plan_sha256"]:raise ValueError("PILOT_TIME_OR_PLAN")
    if plan.get("schema")!="janus.desert_rose.fertile_plan.v1" or len(plan["selected"])>3:raise ValueError("PILOT_PLAN_SCOPE")
    choices=[]
    for c in plan["selected"]:
        hist={route:[] for route in EXACT_ROUTES}
        for e in parent["events"]:
            if e["repository"]==c["repository"] and e["workflow"]==c["workflow"] and e["route"] in hist and e["state"] in ("EXACT_HEAD_OBSERVED","NO_MATCH_IN_RETURNED_WINDOW") and e["transport"]=="HTTP_200":
                hist[e["route"]].append(e)
        matched={(e["source_run"],e["candidate_id"]) for e in hist[EXACT_ROUTES[0]]}&{(e["source_run"],e["candidate_id"]) for e in hist[EXACT_ROUTES[1]]}
        stats={}
        for route in EXACT_ROUTES:
            es=[e for e in hist[route] if (e["source_run"],e["candidate_id"]) in matched]
            stats[route]={"n":len(es),"matches":sum(e["state"]=="EXACT_HEAD_OBSERVED" for e in es),"wall_ns_total":sum(e["wall_ns"] for e in es)}
        # Small-sample deterministic shadow heuristic; never a calibrated forecast.
        chosen=min(EXACT_ROUTES,key=lambda route:(-stats[route]["matches"],stats[route]["wall_ns_total"],route)) if matched else None
        choices.append({"candidate_id":c["id"],"route":chosen,"prior_stats":stats,"paired_prior_count":len(matched),"forecast_probability":None})
    out={"schema":"janus.physarius.roots.memory_shadow.v1","parent_sha256":seal(parent),"parent_run":parent["run_id"],"run":run,"fertile_plan_sha256":plan["plan_sha256"],"choices":choices,"native_tachyon_called":False,"authority_delta":0,"gs_delta":0,"scope":"PREOUTCOME_SHADOW_ONLY"}
    return dict(out,sha256=seal(out))

def memory_exam(parent,plan,result,pre,run):
    if pre!=memory_plan(parent,plan,run):raise ValueError("SHADOW_PRECOMMIT")
    generation=extend_candidate(parent,pre["parent_sha256"],plan,result,run)
    by_id={r["candidate_id"]:r for r in result["rows"]}
    pairs=[]
    for c in pre["choices"]:
        if c["route"] is None:continue
        by_route={x["route"]:x for x in by_id[c["candidate_id"]]["routes"]}
        a=by_route[c["route"]];b=by_route["workflow_exact_head"];d=by_route["repository_exact_head"]
        pairs.append({"candidate_id":c["candidate_id"],"memory_route":c["route"],"memory":a,"fixed_workflow":b,"fixed_repository":d,"same_as_workflow":c["route"]=="workflow_exact_head"})
    def measure(key):
        return {"n":len(pairs),"matches":sum(x[key]["state"]=="EXACT_HEAD_OBSERVED" for x in pairs),"unknown":sum(x[key]["state"]=="UNKNOWN" for x in pairs),"wall_ns_total":sum(x[key]["wall_ns"] for x in pairs)}
    report={"schema":"janus.physarius.roots.memory_shadow_result.v1","precommit_sha256":pre["sha256"],"parent_sha256":pre["parent_sha256"],"generation":generation["generation"],"paired":pairs,"memory":measure("memory"),"fixed_workflow":measure("fixed_workflow"),"fixed_repository":measure("fixed_repository"),"abstentions":len(pre["choices"])-len(pairs),"actual_requests":result["actual_requests"],"route_change_count":sum(not x["same_as_workflow"] for x in pairs),"native_tachyon_called":False,"native_nimb_restore":"HOLD","utility_labels":0,"scope":"SHADOW_PAIRED_ROUTE_MEASUREMENTS_NOT_ACTUAL_SAVINGS","intellectual_gain":"HOLD","gs_delta":0}
    return generation,dict(report,sha256=seal(report))

def self_test():
    r={"repository":"Hawkar-usls/Janus-Demiurge","head_sha":"a"*40,"workflow":"a.yml","candidate_id":"x","routes":[{"route":route,"transport":"HTTP_200","state":"HISTORICAL_REVERIFIED" if route=="historical_control" else "NO_MATCH_IN_RETURNED_WINDOW","matches":1 if route=="historical_control" else 0,"wall_ns":3,"cpu_ns":1} for route in sorted(ROUTES)]}
    a=rows(1,[r]);assert len(a)==3 and all(x["knowledge_utility"] is None for x in a)
    s=aggregate(a);assert sum(x["observed_matches"] for x in s.values())==1 and sum(x["bounded_no_match"] for x in s.values())==2
    try:rows(1,[r,r])
    except ValueError:pass
    else:raise AssertionError("REPLAY")
    c={"id":"x","repository":r["repository"],"head_sha":r["head_sha"],"workflow":r["workflow"]}
    p={"selected":[c]};p["plan_sha256"]=seal(p)
    result={"schema":"janus.desert_rose.fertile_result.v1","plan_sha256":p["plan_sha256"],"rows":[r],"actual_requests":3,**{k:0 for k in ("authority_delta","paid_budget","external_ai_calls","gs_delta","training_rows_admitted")}}
    g2=accumulate({"source":{"run":1},"rows":[r]},p,result,2)
    g3=extend_candidate(g2,seal(g2),p,result,3)
    g4=extend_candidate(g3,seal(g3),p,result,4)
    assert (g2["generation"],g3["generation"],g4["generation"])==(2,3,4)
    assert len(g4["events"])==12 and g4["events"][:9]==g3["events"] and g3["parent_sha256"]==seal(g2)
    assert g4["native_nimb_restore"]=="HOLD" and g4["gs_delta"]==0
    for parent,digest,run in [(g2,"0"*64,3),(g2,seal(g2),2),(dict(g2,route_summary={}),seal(dict(g2,route_summary={})),3)]:
        try:extend_candidate(parent,digest,p,result,run)
        except ValueError:pass
        else:raise AssertionError("INVALID_PARENT_OR_REPLAY_ACCEPTED")
    # Memory choice must be caused by prior paired route costs, not current outcomes.
    import copy
    pp={"schema":"janus.desert_rose.fertile_plan.v1","selected":[c]}
    pp["plan_sha256"]=seal(pp)
    rr=dict(result,plan_sha256=pp["plan_sha256"])
    left=copy.deepcopy(g2)
    for e in left["events"]:
        if e["route"]=="workflow_exact_head":e["wall_ns"]=10
        if e["route"]=="repository_exact_head":e["wall_ns"]=20
    left["route_summary"]=aggregate(left["events"])
    right=copy.deepcopy(left)
    for e in right["events"]:
        if e["route"]=="workflow_exact_head":e["wall_ns"]=30
    right["route_summary"]=aggregate(right["events"])
    a=memory_plan(left,pp,3);b=memory_plan(right,pp,3)
    assert a["choices"][0]["route"]=="workflow_exact_head" and b["choices"][0]["route"]=="repository_exact_head"
    assert a["parent_sha256"]!=b["parent_sha256"]
    g,o=memory_exam(right,pp,rr,b,3)
    assert g["generation"]==3 and g["events"][:len(right["events"])]==right["events"]
    assert o["route_change_count"]==1 and o["intellectual_gain"]=="HOLD"
    empty=copy.deepcopy(pp)
    empty["selected"][0]["workflow"]="unseen.yml"
    empty["plan_sha256"]=seal({k:v for k,v in empty.items() if k!="plan_sha256"})
    assert memory_plan(right,empty,3)["choices"][0]["route"] is None
    try:memory_exam(right,pp,rr,a,3)
    except ValueError:pass
    else:raise AssertionError("WRONG_PRECOMMIT_ACCEPTED")
    print("VASCULAR_MEMORY_SHADOW_CONTROLS=PASS")
    print("DESERT_ROSE_ROOTS_CONTROLS=PASS")
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:self_test()
    elif len(sys.argv)==4:
        seed=read_seed();p=json.loads(Path(sys.argv[1]).read_text());r=json.loads(Path(sys.argv[2]).read_text())
        x=accumulate(seed,p,r,int(os.environ["GITHUB_RUN_ID"]));Path(sys.argv[3]).write_text(json.dumps(x,sort_keys=True,indent=2)+"\n")
        print("DESERT_ROSE_ROOTS_CANDIDATE",len(x["events"]),x["parent_sha256"])
    elif len(sys.argv)==7 and sys.argv[1]=="--extend":
        path=Path(sys.argv[2])
        if path.stat().st_size>8_000_000:raise ValueError("PARENT_SIZE")
        parent=json.loads(path.read_text());p=json.loads(Path(sys.argv[4]).read_text());r=json.loads(Path(sys.argv[5]).read_text())
        x=extend_candidate(parent,sys.argv[3],p,r,int(os.environ["GITHUB_RUN_ID"]));Path(sys.argv[6]).write_text(json.dumps(x,sort_keys=True,indent=2)+"\n")
        print("DESERT_ROSE_ROOTS_EXTENSION_CANDIDATE",x["generation"],len(x["events"]),x["parent_sha256"])
    elif len(sys.argv)==5 and sys.argv[1]=="--pilot-plan":
        parent=restore_pilot();p=json.loads(Path(sys.argv[2]).read_text())
        Path(sys.argv[3]).write_text(json.dumps(parent,sort_keys=True)+"\n")
        pre=memory_plan(parent,p,int(os.environ["GITHUB_RUN_ID"]))
        Path(sys.argv[4]).write_text(json.dumps(pre,sort_keys=True,indent=2)+"\n")
        print("VASCULAR_MEMORY_PRECOMMIT",pre["sha256"],pre["parent_sha256"],flush=True)
    elif len(sys.argv)==8 and sys.argv[1]=="--pilot-exam":
        parent,p,r,pre=[json.loads(Path(x).read_text()) for x in sys.argv[2:6]]
        # Parent file must equal the same independently archive-pinned restore.
        if parent!=restore_pilot():raise ValueError("PILOT_PARENT_CHANGED")
        g,o=memory_exam(parent,p,r,pre,int(os.environ["GITHUB_RUN_ID"]))
        Path(sys.argv[6]).write_text(json.dumps(g,sort_keys=True,indent=2)+"\n")
        Path(sys.argv[7]).write_text(json.dumps(o,sort_keys=True,indent=2)+"\n")
        print("VASCULAR_MEMORY_SHADOW",json.dumps({k:o[k] for k in ("generation","memory","fixed_workflow","fixed_repository","abstentions","route_change_count","intellectual_gain")},sort_keys=True),flush=True)
    else:raise SystemExit("plan result output OR --extend parent expected_parent_sha256 plan result output OR --pilot-plan plan parent precommit OR --pilot-exam parent plan result precommit generation report")
