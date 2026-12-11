"""Separate specialists, immutable fallback, source-only routing descriptors.
Native shadow experiment, never authorizes production or automatic actions."""
import copy,json,os,random,sys,subprocess,time
from pathlib import Path
import torch
from torch.nn import functional as F
from janus_model import semantic_assimilation as s
from janus_model import protected_semantic_plasticity as p
from janus_model.train_registry import load_checkpoint,save_checkpoint,batch_from,tokens,eval_loss
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE
from tools.beacon_external_receiver import seal,check
OUT=Path("compartment")
RANK=32
STEPS=240
PINS={"aura":"1477f3a72c0a26c2cfce846b81dc70d597e8620c","swarm":"dc3fc14bfeafd59c7d7b4ba1463527e34031ee7c","samurai":"d98d80614a738ebb7741bcfaf0b763136f50731c","nimb":"1b7a04e5c5010fc4250d5cea8b2e8b5a6a629696","autodidact":"c6174ee45e6d113aca3b413c661047738ffdfa79","ego":"0c774fa8ae44a30790f15df900ff7ccd9fb78f21"}
def train():
    OUT.mkdir(exist_ok=False)
    o=p.original()
    target,control,sources,excluded=s.acquire(Path("source"),Path("projection"),Path("hrain"))
    assert len(target)==12 and len(sources)==3
    parent=s.init();parent.eval();base=s.tensorhash(parent)
    plan=seal({"schema":"janus.native.compartment.plan.v1","run":os.environ["GITHUB_RUN_ID"],"commit":os.environ["GITHUB_SHA"],"parent":s.PARENT,"parent_tensor":base,"sources":sources,"rank":RANK,"steps":STEPS,"anchor_sha":sha256_file(DEFAULT_ANCHOR),"target_sha":s.sha(s.canon(target)),"routing":"AURA prompt-only BM25; top overlap >= .5; require unambiguous family among hits within .8 of top overlap; otherwise core; no answer or test-family input","lr_rule":"training-only plateau: every 30 steps multiply LR .7 if mean loss improves <2%, floor .00015","production_authority":False})
    s.write(OUT/"plan.json",plan);arms={}
    for source in sources:
        family=source["family"];rows=[r for r in target if r[0] in source["target_ids"]];assert len(rows)==4
        # Questions only: answer values do not enter AURA routing index.
        s.write(OUT/f"{family}-prompts.json",[{"prompt":r[1]} for r in rows])
        model=copy.deepcopy(parent);torch.manual_seed(3616);params=o.attach(model,RANK)
        frozen={k:v.detach().clone() for k,v in model.named_parameters() if not v.requires_grad}
        opt=torch.optim.AdamW(params.values(),lr=.001,weight_decay=0.,foreach=False,fused=False)
        rng=random.Random(3616);losses=[];history=[];prev=None
        model.eval()
        for i in range(STEPS):
            x,y=s.batch(rows,[rng.randrange(len(rows)) for _ in range(4)],model.config.context_length)
            opt.zero_grad(set_to_none=True);z,_=model(x)
            loss=F.cross_entropy(z.reshape(-1,z.shape[-1]),y.reshape(-1),ignore_index=-100)
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True);opt.step()
            losses.append(float(loss))
            if (i+1)%30==0:
                mean=sum(losses[-30:])/30
                if prev is not None and mean>=prev*.98:
                    opt.param_groups[0]["lr"]=max(.00015,opt.param_groups[0]["lr"]*.7)
                history.append({"step":i+1,"loss":mean,"lr":opt.param_groups[0]["lr"]});prev=mean
        assert all(torch.equal(v,frozen[k]) for k,v in model.named_parameters() if k in frozen)
        a=OUT/f"{family}-adapter.pt";torch.save({k:v.detach().cpu().clone() for k,v in params.items()},a)
        o.merge(model);f=OUT/f"{family}.pt";save_checkpoint(f,model,{"research_only":True,"parent_sha256":s.PARENT,"plan":plan["sha256"],"family":family})
        arms[family]={"file_sha256":sha256_file(f),"tensor_sha256":s.tensorhash(model),"adapter_sha256":sha256_file(a),"prompts_sha256":sha256_file(OUT/f"{family}-prompts.json"),"steps":STEPS,"first_loss":losses[0],"last_loss":losses[-1],"lr_history":history,"frozen_exact":True}
    assert s.tensorhash(parent)==base and sha256_file(PROMOTED)==s.PARENT
    report=seal({"schema":"janus.native.compartment.train.v1","plan_sha256":plan["sha256"],"arms":arms,"external_model_calls":0,"production_authority":False})
    s.write(OUT/"train.json",report);print(json.dumps(report,sort_keys=True))
def originals():
    for name,pin in PINS.items():assert s.head(Path(name))==pin
    for path in ("aura/tools","swarm/tools","nimb/tools","autodidact/tools","ego/research/ego"):sys.path.insert(0,str(Path(path).resolve()))
    from aura_semantic_predictive_core_v2 import AuraIndex
    from kenshi_swarm_blackboard import KenshiSwarmBlackboard
    import janus_autodidact_method_memory as memory
    import critic
    from nimb_r2 import Journal
    return AuraIndex,KenshiSwarmBlackboard,memory,critic,Journal
def route(idx,q):
    hits=idx.semantic_search(q,limit=8)
    if not hits:return "core",None
    top=hits[0];score=top["query_overlap"]
    if score<.5:return "core",None
    families={Path(h["source_path"]).name.removesuffix("-prompts.json") for h in hits if h["query_overlap"]>=.8*score}
    if len(families)!=1:return "core",None
    return next(iter(families)),top["content_hash"]
def exam():
    assert not any(Path(x).exists() for x in ("source","projection","hrain","runtime/meta-registry"))
    def block(event,args):
        if event.startswith("socket."):raise RuntimeError("NETWORK_DISABLED")
    sys.addaudithook(block)
    plan0=json.loads((OUT/"plan.json").read_bytes());plan=check(plan0);tr=check(json.loads((OUT/"train.json").read_bytes()))
    assert tr["plan_sha256"]==plan0["sha256"] and plan["run"]==os.environ["GITHUB_RUN_ID"] and plan["commit"]==os.environ["GITHUB_SHA"]
    assert plan["anchor_sha"]==sha256_file(DEFAULT_ANCHOR)
    A,B,memory,critic,Journal=originals();o=p.original()
    parent=s.init();assert s.tensorhash(parent)==plan["parent_tensor"]
    models={"core":parent};idx=A(OUT/"aura.sqlite");bus=B(active_window=256)
    for organ in ("AURA","JANUS","SAMURAI","AUTODIDACT","EGO","NIMB",*tr["arms"]):
        bus.register_agent(organ,"semantic compartment",lineage_id="JANUS:"+organ)
    for family,row in tr["arms"].items():
        f=OUT/f"{family}.pt";m,_=load_checkpoint(f,row["file_sha256"]);assert s.tensorhash(m)==row["tensor_sha256"]
        a=OUT/f"{family}-adapter.pt";assert sha256_file(a)==row["adapter_sha256"]
        restored=copy.deepcopy(parent);params=o.attach(restored,RANK);w=torch.load(a,map_location="cpu",weights_only=True)
        assert set(params)==set(w)
        with torch.no_grad():
            for k,v in params.items():v.copy_(w[k])
        o.merge(restored);assert s.tensorhash(restored)==row["tensor_sha256"]
        models[family]=restored
        pp=OUT/f"{family}-prompts.json";assert sha256_file(pp)==row["prompts_sha256"];idx.ingest_file(pp)
    def deliver(q):
        family,h=route(idx,q)
        assert family in models
        payload={"query_sha256":s.sha(q.encode()),"adapter":family,"semantic_hit":h}
        e=bus.handoff("AURA",["JANUS"],payload);r=bus.inbox("JANUS")[-1]
        assert r["event_id"]==e.event_id and r["payload"]==payload
        return r["payload"]["adapter"]
    cases=json.loads(Path("tests/fixtures/semantic-assimilation-r36b14.json").read_bytes());assert len(cases)==24
    base=s.assess(parent,cases)
    routed=[];oracle=[];routes=[]
    for row in cases:
        k=deliver(row["query"]);routes.append({"id":row["id"],"selected":k,"expected":row["family"]})
        routed.extend(s.assess(models[k],[row]));oracle.extend(s.assess(models[row["family"]],[row]))
    # Existing actual frozen-anchor continuation windows; router receives only prefix.
    # This is a development retention sample, not exhaustive independence.
    anchor=tokens(DEFAULT_ANCHOR);g=torch.Generator().manual_seed(1366);protected=[]
    for j in range(48):
        x,y=batch_from(anchor,1,parent.config.context_length,g);q=s.T.decode(x[0,:64].tolist())
        k=deliver(q);a=x[:,:64];target=y[:,63]
        with torch.no_grad():
            z,_=parent(a);w,_=models[k](a)
        # Exact logits parity is stronger than agreement of greedy output.
        # Use eval mode on both branches (including restored adapters).
        pa=int(z[0,-1].argmax());pb=int(w[0,-1].argmax());gold=int(target[0])
        protected.append({"id":j,"route":k,"parent_exact":pa==gold,"routed_exact":pb==gold,"logits_equal":torch.equal(z,w)})
    idx.close();bus.save(OUT/"swarm.json")
    c=lambda rows,kind:sum(x["correct"] for x in rows if x["kind"]==kind)
    lost=sum(x["parent_exact"] and not x["routed_exact"] for x in protected);old=sum(x["parent_exact"] for x in protected);ret=sum(x["routed_exact"] for x in protected)
    gain=sum(x["correct"] for x in routed)-sum(x["correct"] for x in base)
    passed=lost==0 and all(x["logits_equal"] for x in protected) and c(routed,"paraphrase")>0 and gain>=11
    # Invoke original SAMURAI arithmetic checker on measured counts only.
    const=lambda k,v:{"id":k,"value":v,"expression":{"op":"const","n":v}}
    inp={"identity":"JANUS","claims":[const("old",old),const("lost",lost),const("gained",sum(not x["parent_exact"] and x["routed_exact"] for x in protected)),{"id":"remaining","value":old-lost,"expression":{"op":"sub","args":["old","lost"]}},{"id":"retained","value":ret,"expression":{"op":"add","args":["remaining","gained"]}}],"observations":[]}
    sam=json.loads(subprocess.check_output(["node","-e","const m=require(process.argv[1]);let s='';process.stdin.on('data',x=>s+=x);process.stdin.on('end',()=>console.log(JSON.stringify(m.examine(JSON.parse(s)))));",str(Path("samurai/tools/samurai_cognitive_integrity.js").resolve())],input=json.dumps(inp),text=True,timeout=10))
    assert sam["counts"]["CORRECTED"]==sam["counts"]["HOLD"]==0
    report=seal({"schema":"janus.native.compartment.exam.v1","plan_sha256":plan0["sha256"],"counts":{k:{kind:c(v,kind) for kind in ("replay","paraphrase")} for k,v in (("core",base),("routed",routed),("oracle_diagnostic",oracle))},"routes":routes,"correct_route_count":sum(x["selected"]==x["expected"] for x in routes),"protected":protected,"protected_lost":lost,"anchor_exact_logits":sum(x["logits_equal"] for x in protected),"samurai":sam,"original_aura_swarm_executed":True,"original_agape_executed":False,"adaptive_lr_proxy":True,"source_absent":True,"independent_exam":False,"status":"SHADOW_PASS_HOLD_INDEPENDENT_EXAM" if passed else "REJECT_OR_HOLD","external_model_calls":0,"production_authority":False,"gs_delta":0})
    f=OUT/"exam.json";s.write(f,report)
    head=os.environ["GITHUB_SHA"]
    metrics=lambda n,t:{"correct":n,"total":t}
    before={"facts":metrics(sum(x["correct"] for x in base),len(base)),"protected":metrics(old,len(protected))}
    after={"facts":metrics(sum(x["correct"] for x in routed),len(routed)),"protected":metrics(ret,len(protected))}
    journal={"source":{"repository":"Hawkar-usls/Janus-Demiurge","commit":head,"blob":memory.gitblob(f.read_bytes()),"path":"exam.json"},"run":os.environ["GITHUB_RUN_ID"],"scope":"ACTUAL_PAIRED_RECEIPT","method":"compartment_original_aura_swarm","skill":"native_real_fact_recall","model_family":"JANUS native LoRA","parent":s.PARENT,"candidate":s.sha(s.canon(tr["arms"])),"measurements":{"class_deltas":memory.paired_metrics(before,after),"protected_lost":lost},"cost":memory.costs(optimizer_updates=STEPS*len(tr["arms"])),"decision":"SHADOW_CONFIRMED" if passed else "HOLD"}
    logs,added=memory.append([],journal);assert added and memory.verify_chain(logs)==logs[-1]["event_sha256"]
    review=critic.review(head,{"CONTINUAL_LEARNING":{"verdict":"PASS" if passed else "FAIL","receipt_sha256":sha256_file(f),"change_sha":head}})
    j=Journal(OUT/"nimb.sqlite");state=j.state({"parent":s.PARENT,"arms":tr["arms"],"exam":report["sha256"]});fork=j.fork(0,state)
    assert s.tensorhash(parent)==plan["parent_tensor"] and sha256_file(PROMOTED)==s.PARENT
    s.write(OUT/"custody.json",seal({"journal":logs,"ego":review,"nimb_state":state,"nimb_branch":fork,"parent_preserved":True,"authority":False}))
    print(json.dumps(report,sort_keys=True))
def main(argv=None):
    args=sys.argv[1:] if argv is None else argv
    {"train":train,"exam":exam}[args[0]]()
if __name__=="__main__":main()
