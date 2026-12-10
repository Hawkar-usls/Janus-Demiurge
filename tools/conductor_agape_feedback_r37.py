"""Bounded R3.7 feedback extension of existing CONDUCTOR.
GENESIS measures native E94; CONDUCTOR validates and routes; AGAPE learns
a candidate cost policy; CONDUCTOR observes exact return. No production dispatch.
"""
import base64,copy,hashlib,json,math,os,pathlib,random,statistics,subprocess,sys,time,urllib.error,urllib.parse
from collections import Counter,deque
from pathlib import Path
import relay36 as net
api,fetch,source,digest,sha=net.api,net.fetch,net.source,net.digest,net.sha
BRANCH="agape/r37-causal-metabolism"
TRIAL="AGAPE-R37-GENESIS-E94-FEEDBACK-20261210-01"
OWNER="Hawkar-usls/"
OUT=Path("r37-output")
net.OUT=OUT
REPOS={"genesis":"Janus_Genesis","conductor":"Janus-Demiurge","agape":"Janus-AGAPE","closure":"Janus-Demiurge"}
PARENT="c036f3125c065d63d9cfc079d313548007a7588a"
CPIN="620186a650a33c10fa30a1f3b2b26f8b1c889f0b"
EPIN="10a0597944d79d9989c55ee11b1f30d6c213149e"
R35="95b7c2545214f3e4d981cef656a1ba2f52d4fd910aa6cf3f507465a722871ef2"
def path(stage):return "r37-feedback/"+stage+".json"
def load(repo,ref,p,dest):
    b,pin=source(repo,ref,p);f=Path(dest);f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b);return pin
def conductor():
    root=OUT/"conductor-native"
    for n in ("demiurge_conductor.py","demiurge_full_launcher.py"):
        load("Janus-Demiurge",CPIN,"tools/"+n,root/"tools"/n)
    for n in ("conductor_bell_r1.py","conductor_organism_observation.py"):
        load("Janus-Demiurge","e97a09e10a75333900da36ff11e7797e9bb2fb5d","tools/"+n,root/"tools"/n)
    load("Janus-Demiurge",CPIN,"demiurge/JANUS_CONDUCTOR_POLICY.json",root/"policy.json")
    sys.path.insert(0,str(root.resolve()))
    from tools import demiurge_conductor as c,conductor_bell_r1 as bell
    p=c.load_json(root/"policy.json");c.validate_policy(p)
    assert p["resource_policy"]["paid_provider_calls"] is False and p["resource_policy"]["external_model_calls"] is False
    raw,_=source("Janus","6e7ea10c106ee385fd3fd8b628fda13a20fcce19","organism/JANUS_ORGANISM_v1.json","b5a275892c859d9f5881c143edcd26c6ce13ed87")
    ring=bell.ring(json.loads(raw)["members"])
    assert ring["simulation_habitat"]["repository"]==OWNER+REPOS["genesis"]
    assert ring["value_intelligence"]["repository"]==OWNER+REPOS["agape"]
    return c,p,ring
def read_receipt(stage,con=None):
    repo=REPOS[stage];deadline=time.monotonic()+300
    while True:
        try:
            head=api("repos/"+OWNER+repo+"/commits/"+urllib.parse.quote(BRANCH,safe=""))
            # Conductor branch may also contain closure, so find receipt-introducing commit.
            hs=api("repos/"+OWNER+repo+"/commits?sha="+urllib.parse.quote(BRANCH,safe="")+"&path="+urllib.parse.quote(path(stage),safe="")+"&per_page=2")
            if len(hs)!=1:raise ValueError("RECEIPT_NOT_UNIQUE")
            commit=hs[0]["sha"];raw,blob=fetch(repo,commit,path(stage));rec=json.loads(raw)
            assert rec["trial"]==TRIAL and rec["stage"]==stage and rec["repository"]==OWNER+repo
            assert rec["receipt_sha256"]==digest({k:v for k,v in rec.items() if k!="receipt_sha256"})
            assert rec["authority_delta"]==0 and rec["production_promoted"] is False
            run=api("repos/"+OWNER+repo+"/actions/runs/"+str(rec["run_id"]))
            assert run["head_sha"]==rec["workflow_head"] and run["head_branch"]==BRANCH and run["event"]=="push"
            # Original Conductor's terminal-run observer is used on both remote sides.
            if con:
                observed=con.wait_run(OWNER+repo,rec["run_id"],90,3)
                assert observed["terminal"] and observed["conclusion"]=="success" and observed["headSha"]==rec["workflow_head"]
            if run["status"]=="completed" or con:
                if not con:assert run["conclusion"]=="success"
                return rec,{"repo":OWNER+repo,"commit":commit,"path":path(stage),"blob":blob,"sha256":sha(raw),"receipt_sha256":rec["receipt_sha256"],"run_id":rec["run_id"],"original_conductor_wait_run":bool(con)}
        except urllib.error.HTTPError as e:
            if e.code!=404:raise
        except ValueError as e:
            if str(e)!="RECEIPT_NOT_UNIQUE":raise
        if time.monotonic()>deadline:raise TimeoutError("PREDECESSOR_HOLD:"+stage)
        time.sleep(4)
def publish(stage,payload,edges):
    repo=OWNER+REPOS[stage];assert os.environ["GITHUB_REPOSITORY"].lower()==repo.lower()
    assert os.environ["GITHUB_REF"]=="refs/heads/"+BRANCH
    rec={"schema":"janus.agape.r37.feedback.v1","trial":TRIAL,"stage":stage,"repository":repo,"workflow_head":os.environ["GITHUB_SHA"],"run_id":int(os.environ["GITHUB_RUN_ID"]),"edges":edges,"payload":payload,"authority_delta":0,"production_promoted":False}
    rec["receipt_sha256"]=digest(rec);raw=json.dumps(rec,sort_keys=True,indent=2,allow_nan=False).encode()+b"\n"
    assert len(raw)<1900000
    (OUT/(stage+".json")).write_bytes(raw)
    res=api("repos/"+repo+"/contents/"+path(stage),{"message":"R3.7 "+stage+" create-only receipt","content":base64.b64encode(raw).decode(),"branch":BRANCH})
    commit=res["commit"]["sha"];back,blob=fetch(REPOS[stage],commit,path(stage));assert back==raw
    print("R37_RECEIPT",json.dumps({"stage":stage,"run_id":rec["run_id"],"commit":commit,"blob":blob,"sha256":sha(raw),"receipt_sha256":rec["receipt_sha256"],"edges":edges,"summary":payload["summary"]},sort_keys=True))
    return rec
def genesis():
    raw,pin=source("Janus_Genesis",PARENT,"r36-relay/receipt.json");prev=json.loads(raw)
    assert prev["receipt_sha256"]=="1ea1eb0bdb6dc2b6637f84d46e7792fea9e47c541683c331cdfcbe79f069b8fe"
    assert prev["payload"]["aifc_summary"]["grade"]=="NOT_ADMITTED" and not prev["training_allowed"]
    root=OUT/"e94";root.mkdir(exist_ok=True)
    for n in ("r5_e94_six_state_preserving_switch_cube.py","r5_e92_c4free_conditioned_u24_geometry_counterexample.py"):
        load("Janus-Fundamentum",EPIN,"experiments/"+n,root/n)
    sys.path.insert(0,str(root.resolve()))
    import r5_e94_six_state_preserving_switch_cube as e
    # Original E94 traversal, full finite connected component.
    start=tuple(frozenset(x) for x in e.CLUSTER_CUBICS);q=deque([(start,0)]);seen={e.canonical(start)};geoms=[];edges=0
    while q:
        g,d=q.popleft();assert e.c4free(g) and e.raw_family(g)==e.RAW7
        geoms.append((g,d))
        for nb in e.switch_neighbors(g):
            if not e.preserves_target6(nb):continue
            edges+=1;key=e.canonical(nb)
            if key not in seen:seen.add(key);q.append((nb,d+1))
    assert len(geoms)==64 and edges==384
    # Proof-carrying fast path: same necessary conditions and greedy disjoint
    # cover principle as R3.5; fallback exact original function. No neural guesses.
    def fast(g,m):
        req=set();v=(m>>4)&1
        for c in range(19):
            need=1-((m>>e.PORTS[c])&1 if c in e.PORTS else 0)-int(v and c in e.X_CHECKS)
            if need not in (0,1):return False,0
            if need:req.add(c)
        if len(req)%3:return False,0
        avail=[t for t in g if t<=req]
        if set().union(*avail)!=req:return False,0
        rem=frozenset(req);w=[]
        while rem:
            opts=[t for t in avail if t<=rem]
            if not opts:break
            c=min(rem,key=lambda z:(sum(z in t for t in opts),z))
            opts=[t for t in opts if c in t]
            if not opts:break
            t=min(opts,key=lambda t:tuple(sorted(t)));w.append(t);rem-=t
        if not rem:
            assert sum(map(len,w))==len(req) and frozenset().union(*w)==req
            return True,0
        return e.feasible_mask(g,m),1
    rng=random.Random(3701);rows=[]
    for g,d in geoms:
        gid=digest(e.canonical(g))
        for m in range(32):
            ts={"exact":[],"proof":[]};fallback=None;truth=None
            for rep in range(5):
                arms=["exact","proof"];rng.shuffle(arms)
                for arm in arms:
                    t=time.perf_counter_ns()
                    y=e.feasible_mask(g,m) if arm=="exact" else fast(g,m)
                    elapsed=max(1,time.perf_counter_ns()-t)
                    ts[arm].append(elapsed)
                    if arm=="proof":v,fb=y;fallback=fb if fallback is None else fallback;assert fallback==fb
                    else:v=y
                    if truth is None:truth=bool(v)
                    assert bool(v)==truth==bool(m in e.RAW7)
            rows.append({"geometry":gid,"depth":d,"mask":m,"truth":truth,"exact_ns":int(statistics.median(ts["exact"])),"proof_ns":int(statistics.median(ts["proof"])),"fallback":fallback})
    assert len(rows)==2048
    summary={"geometries":64,"cases":len(rows),"directed_switches":edges,"exact_agreements":len(rows),"exact_fallbacks":sum(r["fallback"] for r in rows),"exact_ns_sum":sum(r["exact_ns"] for r in rows),"proof_ns_sum":sum(r["proof_ns"] for r in rows),"paired_repetitions":5,"aifc_grade":"NOT_ADMITTED","negative_training_allowed":False,"new_hardware_observation":False,"native_HOME_mutated":False,"resident_agent_executed":False}
    publish("genesis",{"summary":summary,"historical_negative":{"source":pin,"receipt_sha256":prev["receipt_sha256"],"grade":"NOT_ADMITTED","training_allowed":False},"experience":{"scope":"controlled E94 component on Genesis runner, not physical science or resident action","source_commit":EPIN,"rows":rows,"rows_sha256":digest(rows),"same_runner_paired_time":True}},[])
def route():
    c,p,ring=conductor();g,edge=read_receipt("genesis",c)
    s=g["payload"]["summary"];exp=g["payload"]["experience"];assert digest(exp["rows"])==exp["rows_sha256"] and s["exact_agreements"]==2048 and s["negative_training_allowed"] is False
    assert g["payload"]["historical_negative"]["grade"]=="NOT_ADMITTED"
    # Existing policy's phase graph; do not call native_select or dispatch APIs.
    assert "THINK" in p["phase_graph"]["SENSE"] and "VERIFY" in p["phase_graph"]["THINK"]
    signal={"schema":"janus.agape.r37.experience_signal.v1","status":"VERIFIED_CONTROLLED_EXPERIENCE","source_receipt_sha256":g["receipt_sha256"],"rows_sha256":exp["rows_sha256"],"negative_grade":"NOT_ADMITTED","training_scope":"LOCAL_COST_ROUTER_ONLY"}
    f=OUT/"experience_signal.json";f.write_text(json.dumps(signal))
    observed=c.bounded_signal(str(f));assert observed["sha256"]==sha(f.read_bytes())
    prompt=c.decision_prompt(source_sha=os.environ["GITHUB_SHA"],current_phase="SENSE",step_count=1,history=[{"workflow":"agape-r37-genesis.yml","phase":"SENSE","status":"CHILD_TERMINAL","conclusion":"success"}],signals=[observed],candidates=[{"phase":"THINK","workflow":"agape-r37-feedback.yml"}])
    proposal={"target":ring["value_intelligence"]["repository"],"existing_node":ring["value_intelligence"]["workflow"],"input":edge,"experience_sha256":exp["rows_sha256"],"scope":"controlled cost-router candidate only","excluded_negative_source":g["payload"]["historical_negative"]["receipt_sha256"],"paid_allowed":False,"authority_delta":0,"production_dispatch_authorized":False}
    publish("conductor",{"summary":{"original_policy_validated":True,"original_wait_run":True,"original_bell_ring":True,"original_bounded_signal":True,"phase":"THINK","native_choice_executed":False,"dispatch_count":0,"status":"BOUNDED_FEEDBACK_ROUTE"},"route":proposal,"route_sha256":c.canonical_sha(proposal),"prompt_sha256":sha(prompt.encode()),"policy_sha256":c.canonical_sha(p)},[edge])
def sig(x):return 1/(1+math.exp(-max(-40,min(40,x))))
def feature(r):
    # Mask bits only, no label, timing, geometry ID, or hidden exact answer.
    return [float((r["mask"]>>i)&1) for i in range(5)]+[1.]
def fit(rows,seed):
    rng=random.Random(seed);h=[[rng.uniform(-.1,.1) for _ in range(6)] for _ in range(8)];w=[rng.uniform(-.1,.1) for _ in range(9)]
    before=digest([h,w]);order=list(range(len(rows)))
    for _ in range(80):
        rng.shuffle(order)
        for k in order:
            r=rows[k];x=feature(r);y=float(r["proof_ns"]<r["exact_ns"])
            a=[math.tanh(sum(b*c for b,c in zip(z,x))) for z in h]+[1.]
            e=sig(sum(b*c for b,c in zip(w,a)))-y
            g=[e*w[j]*(1-a[j]**2) for j in range(8)]
            for j in range(9):w[j]-=.015*(e*a[j]+.001*w[j])
            for j in range(8):
                for i in range(6):h[j][i]-=.015*(g[j]*x[i]+.001*h[j][i])
    assert before!=digest([h,w])
    return {"h":h,"w":w,"before":before,"after":digest([h,w]),"updates":80*len(rows)}
def predict(model,r):
    a=[math.tanh(sum(b*c for b,c in zip(z,feature(r)))) for z in model["h"]]+[1.]
    return sig(sum(b*c for b,c in zip(model["w"],a)))
def evaluate(rows,decide):
    choices=[decide(r) for r in rows]
    return {"cases":len(rows),"proof_selected":sum(choices),"replayed_ns":sum(r["proof_ns"] if x else r["exact_ns"] for r,x in zip(rows,choices)),"exact_fallbacks":sum(r["fallback"] if x else 1 for r,x in zip(rows,choices)),"verified_agreement":len(rows)}
def agape():
    cr,edge=read_receipt("conductor");g,ge=read_receipt("genesis")
    assert cr["payload"]["route"]["input"]==ge|{"original_conductor_wait_run":True}
    assert cr["payload"]["route"]["target"]==OWNER+REPOS["agape"]
    exp=g["payload"]["experience"];rows=exp["rows"];assert digest(rows)==cr["payload"]["route"]["experience_sha256"]
    assert g["payload"]["historical_negative"]["training_allowed"] is False
    # Use original AGAPE advisory for rejected historical source; never train it.
    ag,pin=net.module("Janus-AGAPE","4457f1110d8d638ed54c5daf3ee72b0eba0be04b49f570b2bd58b5f580b05623","agape/conductor.py","agape_conductor")
    proposal={"schema":ag.SCHEMA,"proposal_id":"R37-"+g["receipt_sha256"][:20],**{k:None for k in ag.FIELDS},"affected_parties_reviewed":None,"stop_requested":False};proposal["benefit_evidence_verified"]=False
    advisory=ag.route(proposal);assert advisory["phase"]=="HOLD" and not advisory["execution_permitted"]
    subprocess.run(["gh","run","download","48559597845","--repo",OWNER+REPOS["agape"],"--name","agape-r35-frozen","--dir","r35-parent"],check=True,timeout=90)
    fs=list(Path("r35-parent").rglob("freeze.json"));ws=list(Path("r35-parent").rglob("weights.json"));assert len(fs)==len(ws)==1
    f=json.loads(fs[0].read_bytes());assert sha(fs[0].read_bytes())=="c8ea12202ede7c438cc49ea1cd97e8369dfe3474e77b7ad30ff7d860f79bb777"
    assert sha(ws[0].read_bytes())==f["weights_sha256"]
    weights=json.loads(ws[0].read_bytes());assert len(weights)==6
    for v in weights.values():
        m=v["model"];assert digest([m["w"],m["h"],m["o"]])==m["after_sha"]
    # Geometry-disjoint split, same finite RAW7 family. Fit only depth 0..3.
    tr=[r for r in rows if r["depth"]<=3];va=[r for r in rows if r["depth"]==4];te=[r for r in rows if r["depth"]>=5]
    assert [len(x) for x in (tr,va,te)]==[1344,480,224]
    assert not {r["geometry"] for r in tr}&{r["geometry"] for r in te}
    # Simple per-mask historical median policy is a mandatory non-neural control.
    bymask={m:statistics.median(r["exact_ns"]-r["proof_ns"] for r in tr if r["mask"]==m)>0 for m in range(32)}
    models={str(seed):fit(tr,seed) for seed in (13601,13602,13603)}
    policies={"always_exact":lambda r:False,"always_proof":lambda r:True,"mask_statistic":lambda r:bymask[r["mask"]]}
    for k,m in models.items():policies["mlp_"+k]=lambda r,m=m:predict(m,r)>.5
    validation={k:evaluate(va,v) for k,v in policies.items()}
    selected=min(validation,key=lambda k:validation[k]["replayed_ns"])
    freeze={"selected":selected,"models":models,"validation":validation,"mask_statistic":{str(k):v for k,v in bymask.items()}}
    frozen_sha=digest(freeze)
    test={k:evaluate(te,v) for k,v in policies.items()}
    # Replay measured cost, not end-to-end latency; all timing labels came in same packet.
    best_fixed=min(test[k]["replayed_ns"] for k in ("always_exact","always_proof","mask_statistic"))
    delta=best_fixed-test[selected]["replayed_ns"]
    summary={"fit_cases":len(tr),"validation_cases":len(va),"test_cases":len(te),"trained_heads":len(models),"prior_weight_sets_verified":6,"selected":selected,"test":test,"selected_gain_vs_best_non_neural_ns":delta,"historical_negative_training_allowed":False,"native_advisory":advisory["phase"],"gs":0,"promoted":False}
    publish("agape",{"summary":summary,"freeze":freeze,"freeze_sha256":frozen_sha,"test":test,"parent_weights_sha256":f["weights_sha256"],"negative_advisory":advisory,"source_experience_sha256":exp["rows_sha256"],"limitations":["replay of one runner's timing measurements, no deployment acceleration claim","same RAW7 finite family, geometry split only","test data accessible in same packet, not independent blind witness","no production weights changed"]},[edge,ge])
def closure():
    c,p,ring=conductor();ag,ae=read_receipt("agape",c)
    # The current conductor workflow must not await its own run conclusion.
    # Route was published by the distinct successful conductor route job.
    cr,ce=read_receipt("conductor",c);g,ge=read_receipt("genesis",c)
    assert ag["edges"][0]["receipt_sha256"]==cr["receipt_sha256"]
    assert cr["edges"][0]["receipt_sha256"]==g["receipt_sha256"]
    assert ag["payload"]["source_experience_sha256"]==g["payload"]["experience"]["rows_sha256"]
    assert ag["payload"]["summary"]["historical_negative_training_allowed"] is False
    assert ag["payload"]["summary"]["prior_weight_sets_verified"]==6
    assert digest(ag["payload"]["freeze"])==ag["payload"]["freeze_sha256"]
    assert "VERIFY" in p["phase_graph"]["THINK"] and "REMEMBER" in p["phase_graph"]["VERIFY"]
    # Append-only exact input identity; second application is idempotent, conflict holds.
    journal={}
    def consume(k,v):
        h=digest(v)
        if k in journal:return "IDEMPOTENT" if journal[k]==h else "HOLD_CONFLICT"
        journal[k]=h;return "RECORDED"
    assert consume(TRIAL,ag)== "RECORDED" and consume(TRIAL,ag)=="IDEMPOTENT"
    bad=copy.deepcopy(ag);bad["authority_delta"]=1;assert consume(TRIAL,bad)=="HOLD_CONFLICT"
    summary={"status":"BOUNDED_CAUSAL_FEEDBACK_CLOSED","original_conductor_wait_run":True,"original_policy_validated":True,"phase":"REMEMBER","native_dispatch_count":0,"idempotency_control":"PASS","conflict_control":"PASS","agape":ag["payload"]["summary"],"negative_grade":"NOT_ADMITTED","production_promotion":False}
    publish("closure",{"summary":summary,"journal_identity":journal[TRIAL],"input_experience_sha256":g["payload"]["experience"]["rows_sha256"],"scope":"one shot experimental Conductor extension, not main autonomous cycle or independent AIFC/EGO/SNAP"},[ge,ce,ae])
if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    {"genesis":genesis,"conductor":route,"agape":agape,"closure":closure}[sys.argv[1]]()
