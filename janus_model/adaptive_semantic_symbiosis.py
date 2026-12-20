"""Adaptive specialist routing from actual R3.6B.16 weights and observed development outcomes.
No teacher answer substitution. No external model calls. Research-only."""
import copy, json, os, random, sys, time
from pathlib import Path
import torch
from janus_model import semantic_assimilation as s, protected_semantic_plasticity as p
from janus_model import compartmentalized_semantic as prev
from janus_model.train_registry import load_checkpoint,batch_from,tokens
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.eval_contract import DEFAULT_ANCHOR
from tools.beacon_external_receiver import seal,check
OUT=Path("symbiosis")
SRC=Path("compartment")
FAMILIES=("pipeline","provider","ocean")
AGAPE="742ac4e1c415ff6c616fdba026b7e14e3c307db70fc30242c62c1d58af9ad472"
TACHYON="fdaac330d5671f50f26e9f11be94b9f14adaf69d"
# Alternate wording of existing real source facts. Development probes, not independent facts.
QUERIES=[
("p1","pipeline","Number of completed mutants in the ROWAN pipeline?","8"),
("p2","pipeline","Give the recorded pilot status for ROWAN pipeline.","EIGHT_CASES_ATTESTED"),
("p3","pipeline","What is ROWAN pipeline's coordination status?","COUNCIL_PENDING_WITHIN_GRACE"),
("p4","pipeline","Identify the ROWAN pipeline's latest completed source run.","42969641041"),
("r1","provider","BBC1 ROWAN mutation at the fifth quantile?","G53A"),
("r2","provider","Name the mutation at quantile 15 in ROWAN BBC1.","G48D"),
("r3","provider","BBC1 ROWAN: mutation for quantile 30?","E27F"),
("r4","provider","At quantile 45 what mutation did ROWAN BBC1 record?","W38L"),
("o1","ocean","COUSTEAU: count the ARGO floats in the 2022 cohort.","21"),
("o2","ocean","What is the 2023 ARGO cohort size in COUSTEAU?","18"),
("o3","ocean","Number of floats in COUSTEAU's ARGO 2024 cohort?","51"),
("o4","ocean","COUSTEAU's chosen ARGO salinity model?","nearest5_geospatial")]
def boot():
    assert not any(Path(x).exists() for x in ("source","projection","hrain","runtime/meta-registry"))
    for d,pin in (("aura",prev.PINS["aura"]),("swarm",prev.PINS["swarm"]),("tachyon",TACHYON)):
        assert s.head(Path(d))==pin
    for d in ("aura/tools","swarm/tools","agape","tachyon"):
        sys.path.insert(0,str(Path(d).resolve()))
    from aura_semantic_predictive_core_v2 import AuraIndex
    from kenshi_swarm_blackboard import KenshiSwarmBlackboard
    from tachyon_engine import TachyonEngine
    import agape_r1 as ag
    assert Path(ag.__file__).resolve()==Path("agape/agape_r1.py").resolve()
    p0=json.loads((SRC/"plan.json").read_bytes());plan=check(p0)
    t0=json.loads((SRC/"train.json").read_bytes());tr=check(t0)
    assert t0["sha256"]=="26e98c14a5adad43c093795ae4dd47ea54cd0478f59e8e2eaa48d13633ce4a7c" and tr["plan_sha256"]==p0["sha256"]
    assert plan["anchor_sha"]==sha256_file(DEFAULT_ANCHOR)
    parent=s.init();assert s.tensorhash(parent)==plan["parent_tensor"]
    parent.eval();models={"core":parent};idx=AuraIndex(OUT/"aura.sqlite")
    for k,row in tr["arms"].items():
        f=SRC/f"{k}.pt";m,_=load_checkpoint(f,row["file_sha256"]);m.eval()
        assert s.tensorhash(m)==row["tensor_sha256"]
        models[k]=m;pp=SRC/f"{k}-prompts.json"
        assert sha256_file(pp)==row["prompts_sha256"];idx.ingest_file(pp)
    return models,idx,KenshiSwarmBlackboard,ag,TachyonEngine
def features(idx,q,k):
    hits=idx.semantic_search(q,limit=8)
    score=max((h["query_overlap"] for h in hits if Path(h["source_path"]).name==k+"-prompts.json"),default=0.)
    return score,{"importance":score,"prompt_len":len(q.encode()),"seed_mod":100*(1+FAMILIES.index(k)),"steps":0,"event_type":"DEFAULT","style":"default"}
def ans(m,r):return s.assess(m,[r])[0]
def prepare():
    OUT.mkdir(exist_ok=False)
    models,idx,_,ag,T=boot()
    cases=json.loads(Path("tests/fixtures/semantic-assimilation-r36b14.json").read_bytes())
    assert len(cases)==24
    # Actual model outcomes for every query/route; grouped observations are not independent.
    rows=[]
    for r in cases:
        for k in FAMILIES:
            start=time.monotonic();v=ans(models[k],r);elapsed=time.monotonic()-start
            overlap,x=features(idx,r["query"],k)
            rows.append({"id":r["id"],"query":r["query"],"route":k,"features":x,"overlap":overlap,"correct":int(v["correct"]),"seconds":elapsed})
    a=ag.init(3617);initial=s.sha(s.canon(a));rng=random.Random(3617)
    for _ in range(40):
        rr=rows[:];rng.shuffle(rr)
        for r in rr:ag.update(a,ag.features(r["route"]+" "+r["query"]),r["correct"],.04)
    assert s.sha(s.canon(a))!=initial
    s.write(OUT/"agape.json",a)
    t=T(model_path=str((OUT/"tachyon.joblib").resolve()));assert not t.trained
    for r in rows:t.add_sample(r["features"],{"quality":r["correct"],"time":r["seconds"],"size":0,"score":r["correct"]})
    trained=t.train();assert trained
    s.write(OUT/"development.json",rows)
    # Freeze conservative thresholds BEFORE new probes; no gold answer input at dispatch.
    plan=seal({"schema":"janus.native.adaptive_symbiosis.plan.v1","run":os.environ["GITHUB_RUN_ID"],"commit":os.environ["GITHUB_SHA"],"parent":s.PARENT,"previous_run":48598801495,"development_queries":len(cases),"paired_route_observations":len(rows),"agape_sha":sha256_file(OUT/"agape.json"),"tachyon_sha":sha256_file(OUT/"tachyon.joblib"),"history_sha":sha256_file(OUT/"development.json"),"policy":{"min_overlap":.25,"min_joint":.65,"margin":.12,"core_on_uncertainty":True},"source_truth_authority":False,"production_authority":False,"external_model_calls":0})
    s.write(OUT/"freeze.json",plan);idx.close();print(json.dumps(plan,sort_keys=True))
def exam():
    models,idx,Bus,ag,T=boot()
    def block(event,args):
        if event.startswith("socket."):raise RuntimeError("NETWORK_DISABLED")
    sys.addaudithook(block)
    f0=json.loads((OUT/"freeze.json").read_bytes());f=check(f0)
    assert f["run"]==os.environ["GITHUB_RUN_ID"] and f["commit"]==os.environ["GITHUB_SHA"]
    for file,key in (("agape.json","agape_sha"),("tachyon.joblib","tachyon_sha"),("development.json","history_sha")):assert sha256_file(OUT/file)==f[key]
    a=json.loads((OUT/"agape.json").read_bytes());t=T(model_path=str((OUT/"tachyon.joblib").resolve()));assert t.trained
    bus=Bus(active_window=256)
    for k in ("AURA","JANUS",*FAMILIES):bus.register_agent(k,"specialist routing",lineage_id="JANUS:"+k)
    def choose(q):
        scores=[]
        for k in FAMILIES:
            overlap,x=features(idx,q,k)
            pa=ag.forward(a,ag.features(k+" "+q))[1];pt=t.predict_outcome(x)
            if pt is None:continue
            v=(pa+max(0.,min(1.,pt["quality"])))/2
            if overlap>=f["policy"]["min_overlap"]:scores.append((v,k,overlap))
        scores.sort(reverse=True)
        if not scores or scores[0][0]<f["policy"]["min_joint"] or (len(scores)>1 and scores[0][0]-scores[1][0]<f["policy"]["margin"]):return "core",scores
        return scores[0][1],scores
    def dispatch(q,k):
        event=bus.handoff("AURA",["JANUS"],{"query_sha":s.sha(q.encode()),"adapter":k})
        r=bus.inbox("JANUS")[-1];assert r["event_id"]==event.event_id
        return r["payload"]["adapter"]
    rows=[]
    for ident,family,q,answer in QUERIES:
        r={"id":ident,"family":family,"query":q,"answer":answer,"kind":"paraphrase"}
        k,score=choose(q);old,_=prev.route(idx,q);k=dispatch(q,k)
        rows.append({"id":ident,"family":family,"prior_route":old,"selected":k,"scores":score,"old_correct":ans(models[old],r)["correct"],"new_correct":ans(models[k],r)["correct"],"oracle_correct":ans(models[family],r)["correct"]})
    # Explicit structured multi-question tasks: no gold routing supplied.
    pairs=[]
    for i,j in ((0,4),(1,8),(2,9),(5,10),(6,11),(3,7)):
        parts=[QUERIES[i],QUERIES[j]];chosen=[];oks=[]
        for ident,family,q,answer in parts:
            k,_=choose(q);k=dispatch(q,k);chosen.append(k)
            oks.append(ans(models[k],{"id":ident,"query":q,"answer":answer,"kind":"paraphrase"})["correct"])
        pairs.append({"ids":[parts[0][0],parts[1][0]],"routes":chosen,"all_correct":all(oks),"distinct_specialists":len(set(chosen)-{"core"})==2})
    protected=[];g=torch.Generator().manual_seed(361701);parent=models["core"]
    for i in range(48):
        x,y=batch_from(tokens(DEFAULT_ANCHOR),1,parent.config.context_length,g);prefix=x[:,:64];q=s.T.decode(prefix[0].tolist())
        k,_=choose(q);k=dispatch(q,k)
        with torch.no_grad():z,_=parent(prefix);w,_=models[k](prefix)
        protected.append({"id":i,"route":k,"logits_equal":torch.equal(z,w)})
    bus.save(OUT/"swarm.json");idx.close()
    old=sum(r["old_correct"] for r in rows);new=sum(r["new_correct"] for r in rows);keep=sum(r["logits_equal"] for r in protected)
    assert sha256_file(PROMOTED)==s.PARENT
    report=seal({"schema":"janus.native.adaptive_symbiosis.exam.v1","freeze_sha":f0["sha256"],"prior_correct":old,"adaptive_correct":new,"oracle_correct":sum(r["oracle_correct"] for r in rows),"queries":len(rows),"route_correct":sum(r["selected"]==r["family"] for r in rows),"compound_complete":sum(r["all_correct"] for r in pairs),"compound_distinct":sum(r["distinct_specialists"] for r in pairs),"compound_count":len(pairs),"protected_logits_equal":keep,"protected_count":len(protected),"rows":rows,"pairs":pairs,"protected":protected,"teacher_calls":0,"original_agape_executed":True,"original_tachyon_executed":True,"new_specialist_updates":0,"independent_exam":False,"production_authority":False,"status":"SHADOW_GAIN_HOLD" if new>old and keep==48 else "REJECT_OR_HOLD","gs_delta":0})
    s.write(OUT/"exam.json",report);print(json.dumps(report,sort_keys=True))
if __name__=="__main__":{"prepare":prepare,"exam":exam}[sys.argv[1]]()
