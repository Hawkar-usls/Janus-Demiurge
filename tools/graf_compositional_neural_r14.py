"""R1.4: compose independently admitted immutable LoRA deltas.
iNaiHR original association engine and AURA original semantic index route
research inference; no new training, no production permission.
"""
import copy, hashlib, importlib.util, json, math, os, sys
from pathlib import Path
import torch
from janus_model import train_registry as native
from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE,contract_identity
from janus_model.extensions.temporal_address import seal,verified
from tools import graf_causal_nutrition_r13a as graf
OUT=Path("runtime/composition")
ARCH=Path("inputs/archive/research/nimb_graf_assimilation")
DATA=Path("inputs/data")
SPECS={
 "retrocausality":("48549235535-1","13601-lora-predictive-protected-adapter.json",13601,"lora-predictive-protected","953cadf200b5c926229af8ff2651f06bc08db696101f78af572953f080a886db","c53ae9a2bad8132867e9718e01296ab5dda647a4496c4e474ace3189083cf8bb"),
 "hrain":("48550865375-1","13703-lora-root-predictive-protected-adapter.json",13703,"lora-root-predictive-protected","10669cd4990da480da2779e9066c207a11f85603aece6dfd3f6c2785d3788130","0c030e05ed8fb9d09ee236e0628080462d92b9f785de094f12f4c057abb5d9cd")}
QUERIES={"old":"retrocausality","new":"HRAIN","joint":"HRAIN retrocausality","unknown":"unmatched_zzyzx_7391"}
WEIGHTS={"root":(0.,0.),"old":(1.,0.),"new":(0.,1.),"sum":(1.,1.),"half":(.5,.5)}
def req(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x") as f:json.dump(x,f,sort_keys=True,allow_nan=False);f.write("\n")
def loadmod(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def setup():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);graf.policy()
def restore():
    m=loadmod("original_plasticity",Path("inputs/plasticity/tools/mass_entity_r14_protected_plasticity.py"))
    root,_=native.load_checkpoint(Path("janus_model/checkpoints/promoted.pt"),expected_sha256=graf.PIN)
    models={};sources={};contracts={}
    for topic,(folder,name,seed,arm,digest,manifest_digest) in SPECS.items():
        d=ARCH/folder;manifest=read(d/"manifest.json")
        req(verified(manifest) and manifest["sha256"]==manifest_digest and manifest["parent"]==graf.PIN and not manifest["production_promoted"],"NIMB_MANIFEST")
        for n in ("contract.json","result.json",name):req(sha(d/n)==manifest["files"][n],"NIMB_BYTES")
        c=read(d/"contract.json");r=read(d/"result.json")
        req(verified(c) and verified(r) and r["plan"]==c["sha256"],"RECEIPT")
        row=next(x for x in r["rows"] if x["seed"]==seed and x["arm"]==arm)
        req(row["research_gate_pass"] and row["restored"] and row["tensor_sha256"]==digest and row["adapter_sha256"]==manifest["files"][name],"ADMISSION")
        a=read(d/name);req(a["parent"]==graf.PIN and a["rank"]==8,"ADAPTER_PARENT")
        model=copy.deepcopy(root);params=m.attach(model,8)
        req(set(params)==set(a["parameters"]),"ADAPTER_KEYS")
        with torch.no_grad():
            for k,v in params.items():
                z=torch.tensor(a["parameters"][k],dtype=v.dtype);req(z.shape==v.shape and bool(torch.isfinite(z).all()),"ADAPTER_SHAPE");v.copy_(z)
        m.merge(model);model.eval();req(m.tensorhash(model)==digest,"NIMB_RECONSTRUCTION")
        models[topic]=model;contracts[topic]=c
        sources[topic]={"topic":topic,"adapter_sha256":manifest["files"][name],"tensor_sha256":digest,"manifest_sha256":manifest_digest,"run_id":manifest["run_id"],"source_commit":c["source_commit"],"research_only":True}
    return m,root,models,sources,contracts
def make(root,models,weights):
    # Compose actual merged parameter deltas, not LoRA factors (avoids cross terms).
    a,b=weights;out=copy.deepcopy(root);rs=root.state_dict();old=models["retrocausality"].state_dict();new=models["hrain"].state_dict()
    with torch.no_grad():
        for k,v in out.state_dict().items():
            if v.is_floating_point():v.copy_(rs[k]+a*(old[k]-rs[k])+b*(new[k]-rs[k]))
    out.eval();return out
def tensors(contracts):
    c=contracts["hrain"];d=DATA
    for n,h in c["files"].items():req(sha(d/n)==h,"SEALED_DATA")
    prior=contracts["retrocausality"]
    for n,h in prior["files"].items():
        if n.startswith("domain-"):req(sha(d/("old-"+n[7:]))==h,"OLD_DATA")
    def tok(p):return torch.tensor(list(p.read_bytes()),dtype=torch.long)
    return {"general":tok(d/"general.bin"),"anchor":native.tokens(DEFAULT_ANCHOR),
       "old_dev":[tok(p) for p in sorted(d.glob("old-train-*.bin"))],"new_dev":[tok(p) for p in sorted(d.glob("domain-train-*.bin"))],
       "old":[tok(p) for p in sorted(d.glob("old-test-*.bin"))],"new":[tok(p) for p in sorted(d.glob("domain-test-*.bin"))]}
def graph_route(sources):
    # Adapt verified adapter receipts to HRain graph schema. This is an adapter
    # capability projection, not a claim to have loaded the full HRain graph.
    ina=loadmod("original_inaihr",Path("inputs/inaihr/tools/janus_autonomous_semantic_evolution.py"))
    aura=loadmod("original_aura",Path("inputs/aura/tools/aura_semantic_predictive_core_v2.py"))
    nodes=[{"id":"capability:root","label":"JANUS immutable LoRA capabilities","readOnly":True}]
    for topic,s in sources.items():
        nodes.append({"id":"obj:"+topic,"label":topic,"parentId":"capability:root","path":"adapters/"+topic+".json","sourceSha256":s["adapter_sha256"],"status":"RESEARCH_ADMITTED","readOnly":True,"lineageKey":"native-root"})
        write(OUT/"catalog"/(topic+".json"),s)
    registry={"schema":"janus.hrain.registry_graph_index.v1_0","sourceCommit":os.environ["GITHUB_SHA"],"repository":os.environ["GITHUB_REPOSITORY"],"nodes":nodes,"nodeCount":len(nodes),"linkCount":2}
    association=ina.build(registry,None)
    req(association["created_this_run"] and all(not c["authority"]["truth"] and not c["authority"]["automatic_promotion"] for c in association["candidates"]),"ASSOCIATION_BOUNDARY")
    write(OUT/"association.json",association)
    index=aura.AuraIndex(OUT/"route.sqlite")
    for topic in sources:index.ingest_file(OUT/"catalog"/(topic+".json"))
    routes={}
    for task,q in QUERIES.items():
        hits=index.semantic_search(q,limit=12)
        topics=sorted({Path(h["source_path"]).stem for h in hits if h["query_overlap"]>0 and Path(h["source_path"]).stem in sources})
        chosen="sum" if len(topics)==2 else ("old" if topics==["retrocausality"] else "new" if topics==["hrain"] else "root")
        routes[task]={"query":q,"topics":topics,"chosen":chosen,"hits":[{"topic":Path(h["source_path"]).stem,"hash":h["content_hash"],"overlap":h["query_overlap"]} for h in hits]}
    index.close()
    req(routes["unknown"]["chosen"]=="root","UNKNOWN_ABSTENTION")
    return routes
def eval_set(model,items,seed):
    return sum(native.eval_loss(model,x,24,4,seed+i) for i,x in enumerate(items))/len(items)
def prepare():
    setup();m,root,models,sources,contracts=restore();data=tensors(contracts)
    sys.path.insert(0,str(Path("inputs/swarm/tools").resolve()))
    from kenshi_swarm_runtime import KenshiSpiralSwarmRuntime
    swarm=KenshiSpiralSwarmRuntime()
    for topic,s in sources.items():swarm.register_agent(topic,"IMMUTABLE_NEURAL_SPECIALIST",lineage_id="JANUS:"+topic,local_state=s)
    swarm.register_agent("AURA","ROUTER",lineage_id="JANUS:AURA",local_state={"research_only":True})
    for topic,s in sources.items():swarm.handoff(topic,["AURA"],s)
    swarm.save(OUT/"swarm.json")
    routes=graph_route(sources)
    # Pre-outcome additive prediction on training portions; not an attested
    # TACHYON neural composition model. New independent outcome tests later.
    dev={}
    for name,weights in WEIGHTS.items():
        model=make(root,models,weights)
        dev[name]=[eval_set(model,data[k],7113) for k in ("old_dev","new_dev")]
    predicted_sum=[dev["old"][i]+dev["new"][i]-dev["root"][i] for i in range(2)]
    plan=seal({"schema":"janus.compositional_neural.r14.plan.v1","run":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"parent":graf.PIN,"sources":sources,"routes":routes,"recipes":WEIGHTS,"development":dev,"additive_prediction_sum":predicted_sum,"forecast_status":"STATISTICAL_HYPOTHESIS_NOT_TACHYON_NEURAL_ATTESTATION","association_sha256":sha(OUT/"association.json"),"swarm_sha256":sha(OUT/"swarm.json"),"final_holdout_feedback":False,"paid_calls":0,"authority_delta":0})
    write(OUT/"plan.json",plan);print("COMPOSITION_PLAN",json.dumps(plan),flush=True)
def exam():
    setup();m,root,models,sources,contracts=restore();p=read(OUT/"plan.json")
    req(verified(p) and p["run"]==os.environ["GITHUB_RUN_ID"] and p["head"]==os.environ["GITHUB_SHA"] and p["sources"]==sources,"PLAN")
    req(sha(OUT/"association.json")==p["association_sha256"] and sha(OUT/"swarm.json")==p["swarm_sha256"],"GRAPH_HASH")
    d=tensors(contracts);c=contract_identity(Path(DEFAULT_ANCHOR))
    req(c["contract_sha256"]==contracts["hrain"]["eval_contract"],"EVAL_CONTRACT")
    bank=m.bank((DATA/"general.bin").read_bytes(),14901,32);before=m.probe(root,bank)
    def metrics(model):
        return {"general":native.eval_loss(model,d["general"],EVAL_BATCHES,EVAL_BATCH_SIZE,int(c["adaptive"]["seed"])),
          "anchor":native.eval_loss(model,d["anchor"],EVAL_BATCHES,EVAL_BATCH_SIZE,int(c["anchor"]["seed"])),
          "old":eval_set(model,d["old"],4417),"new":eval_set(model,d["new"],4417)}
    rows={}
    for name,weights in WEIGHTS.items():
        model=make(root,models,weights);after=metrics(model);probes=m.probe(model,bank)
        rows[name]={"metrics":after,"tensor_sha256":m.tensorhash(model),"lost":sum(x["correct"] and not y["correct"] for x,y in zip(before,probes))}
    baseline=rows["root"]["metrics"]
    for r in rows.values():
        x=r["metrics"];r["native_gate"]=native.promotion_gate(candidate_loss=x["general"],incumbent_loss=baseline["general"],candidate_anchor_loss=x["anchor"],incumbent_anchor_loss=baseline["anchor"])
    routed={task:{"chosen":r["chosen"],**rows[r["chosen"]]} for task,r in p["routes"].items()}
    joint=rows["sum"]["metrics"]
    preserved=joint["old"]<=rows["old"]["metrics"]["old"]*1.0005 and joint["new"]<=rows["new"]["metrics"]["new"]*1.0005
    req(m.tensorhash(models["retrocausality"])==sources["retrocausality"]["tensor_sha256"] and m.tensorhash(models["hrain"])==sources["hrain"]["tensor_sha256"],"SAMURAI_IMMUTABLE")
    result=seal({"schema":"janus.compositional_neural.r14.result.v1","plan":p["sha256"],"run":p["run"],"rows":rows,"routes":routed,"joint_retains_specialists":preserved,"joint_research_pass":preserved and rows["sum"]["native_gate"]["promote"] and rows["sum"]["lost"]==0,"specialists_immutable":True,"production_promoted":False,"gs_delta":0,"original_tachyon_composition_attested":False,"original_ego_snap_attested":False,"paid_calls":0})
    write(OUT/"result.json",result);print("COMPOSITION_RESULT",json.dumps(result),flush=True)
if __name__=="__main__":{"prepare":prepare,"exam":exam}[sys.argv[1]]()
