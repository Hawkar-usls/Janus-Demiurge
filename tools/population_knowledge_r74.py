"""R7.4A: actual registry JSON exposure, matched own/random/gradient-ranked.
No production or research working-pointer changes. No learned ranking claim.
"""
import copy,gzip,importlib.util,json,math,os,random,statistics,subprocess,time
from pathlib import Path
import torch
from tools import demiurge_population_r7 as pop,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from janus_model import train_registry as n,corpus
from janus_model.extensions.temporal_address import seal,verified
TARGET="c315d70804548b8c3e5dbb07d678fdf7eb52407b1c39cfbcaba8d3e6dbf0422b"
R73="dd0bc889649bad5e6fc27f0131fe4a98771ff1875a367dca98303bb640c1f2b4"
GENESIS="bb3a8c17a73e8c6bdb248b7c2ace3b5626a4c5db"
OUT=Path("runtime/r74")
DEST=Path("janus_model/state/population-r74")/TARGET
ARMS=("OWN_ONLY","RANDOM_JSON","GRADIENT_RANKED_JSON")
SEED=57401
STEPS=12
LR=1.5e-5
def need(x,msg):
    if not x:raise ValueError(msg)
def batch(stream,count,ctx,g):return n.batch_from(stream,count,ctx,g)
def tokens(text,path):
    path.write_text(corpus.scrub(text),encoding="utf-8");return n.tokens(path)
def grad(model,xy):
    logits,loss=model(*xy)
    gs=torch.autograd.grad(loss,tuple(model.parameters()))
    return float(loss.detach()),torch.cat([g.detach().reshape(-1).double() for g in gs])
def assess(model,datasets,anchor,held):
    return {"protected":r.evaluate(model,datasets,anchor),"registry_held":[n.eval_loss(model,s,8,8,57471+i) for i,s in enumerate(held)]}
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R74_SCOPE")
    if (DEST/"result.json").exists():print("R74_HOLD_ALREADY_OBSERVED");return
    current=pop.head();need(current and current["sha256"]==TARGET and current["cycle"]==3,"R74_PARENT")
    prev=pop.check(pop.read(Path("janus_model/state/population-r73")/TARGET/"result.json"))
    need(prev["sha256"]==R73 and prev["agent_gradient_updates"]==48,"R74_R73")
    need(subprocess.check_output(["git","-C","genesis-r74","rev-parse","HEAD"],text=True).strip()==GENESIS,"R74_GENESIS")
    compiler=Path("genesis-r74/tools/population_knowledge_r74.py")
    spec=importlib.util.spec_from_file_location("genesis_knowledge",compiler);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    pool=mod.compile_pool(Path("registry-r74"))
    pop.c.configure();OUT.mkdir(parents=True,exist_ok=True);p.OUT=OUT
    train=[];held=[];sources=[]
    for i,v in enumerate(pool):
        tr=OUT/f"source-{i}-train.txt";he=OUT/f"source-{i}-held.txt"
        train.append(tokens(v["train"],tr));held.append(tokens(v["held"],he))
        sources.append({**{k:z for k,z in v.items() if k not in ("train","held")},"train_sha256":pop.c.filehash(tr),"held_sha256":pop.c.filehash(he)})
    need(len(set(s["train_sha256"] for s in sources))==len(sources)==6 and not {s["train_sha256"] for s in sources}&{s["held_sha256"] for s in sources},"R74_SPLIT")
    datasets={a:p.build(a) for a in p.AGENTS}
    pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R74_CORPUS")
    anchor=n.tokens(n.DEFAULT_ANCHOR);models={};parent_states={};choices={};banks={}
    # Freeze training-only document rankings and actual batch identities.
    for a in p.AGENTS:
        entry=current["agents"][a]["working"];need(entry is not None,"R74_PARENT_MISSING")
        model,m,state=pop.unpack(pop.ROOT,entry,OUT/(a+"-parent"));models[a]=model;parent_states[a]=(entry,m,state)
        ctx=model.config.context_length
        g=torch.Generator().manual_seed(SEED+1)
        own=batch(datasets[a][0][0],4,ctx,g)
        _,u=grad(model,own);un=float(u.norm());scores=[]
        for i,s in enumerate(train):
            x=batch(s,4,ctx,torch.Generator().manual_seed(SEED+100+i))
            loss,v=grad(model,x);vn=float(v.norm());dot=float(torch.dot(u,v))
            score=dot/max(un*vn,1e-30)
            need(math.isfinite(score) and math.isfinite(loss),"R74_RANK")
            scores.append({"index":i,"train_loss":loss,"gradient_cosine":score,"probe_batch_sha256":pop.c.batch_digest(*x)})
        ranked=max(range(len(scores)),key=lambda i:scores[i]["gradient_cosine"])
        rand=random.Random(SEED+(0 if a==p.AGENTS[0] else 1)).randrange(len(train))
        choices[a]={"scores":scores,"random_index":rand,"ranked_index":ranked,"same_selection":rand==ranked,"own_probe_sha256":pop.c.batch_digest(*own)}
        bank=[]
        for step in range(STEPS):
            common=batch(datasets[a][0][0],8,ctx,g)
            extra=batch(datasets[a][0][0],4,ctx,g)
            by={}
            for arm,index in zip(ARMS,(None,rand,ranked)):
                replacement=extra if index is None else batch(train[index],4,ctx,torch.Generator().manual_seed(SEED+200+step))
                by[arm]=(torch.cat([common[0],replacement[0]]),torch.cat([common[1],replacement[1]]))
            bank.append((common,by))
        banks[a]=bank
    plan=seal({"schema":"janus.population.knowledge.r74.plan.v1","run":os.environ["GITHUB_RUN_ID"],"parent":TARGET,"r73_negative_forecast":R73,"registry_commit":mod.REGISTRY,"genesis_commit":GENESIS,"compiler_sha256":pop.c.filehash(compiler),"sources":sources,"choices":choices,"ranker":"TRAIN_ONLY_GRADIENT_COSINE_HEURISTIC_NOT_LEARNED","ranking_gradient_probes":14,"seed":SEED,"steps":STEPS,"lr":LR,"document_sequences":4,"common_sequences":8,"arms":list(ARMS),"batch_hashes":{a:[{"common":pop.c.batch_digest(*common),**{k:pop.c.batch_digest(*v) for k,v in by.items()}} for common,by in banks[a]] for a in p.AGENTS},"authority":False})
    pop.write(OUT/"plan.json",plan);print("R74_PLAN",plan["sha256"],json.dumps(choices,sort_keys=True),flush=True)
    results={}
    for a in p.AGENTS:
        base=assess(models[a],datasets,anchor,held);arms={};peer=next(k for k in p.AGENTS if k!=a)
        for arm in ARMS:
            n.seed_everything(SEED);model=copy.deepcopy(models[a]).train()
            entry,m,state=parent_states[a];opt=torch.optim.AdamW(model.parameters(),lr=state["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
            g=torch.Generator().manual_seed(SEED)
            offset=pop.c.inherit_optimizer(OUT/(a+"-parent"),m["identity"],m["sha256"],model,opt,g,alpha=1.,beta=1.)
            opt.param_groups[0]["lr"]=LR;need(offset==36,"R74_OPTIMIZER")
            traces=[];started=time.process_time()
            for i,(_,by) in enumerate(banks[a],1):
                x,y=by[arm];logits,loss=model(x,y);value=n.maat_guarded_step(model,opt,logits,loss,i)
                traces.append({"step":i,"batch_sha256":pop.c.batch_digest(x,y),"loss_hex":value.hex()})
            after=assess(model,datasets,anchor,held)
            own=base["protected"];new=after["protected"]
            gate=n.promotion_gate(candidate_loss=new[a],incumbent_loss=own[a],candidate_anchor_loss=new["anchor"],incumbent_anchor_loss=own["anchor"])
            peer_ok=new[peer]<=own[peer]*1.0005
            selected=None if arm==ARMS[0] else choices[a]["random_index" if arm==ARMS[1] else "ranked_index"]
            ident={"agent":a,"parent":entry["tensor_sha256"],"plan":plan["sha256"],"arm":arm,"steps":STEPS,"batch_size":12,"lr":LR,"seed":SEED,"config":model.config.to_dict(),"runtime":pop.c.fingerprint(),"optimizer_step_offset":offset}
            work=OUT/(a+"-"+arm);cr=pop.c.save(work,ident,model,opt,g,traces)
            arc=OUT/(a+"-"+arm+".json.gz");arc.write_bytes(gzip.compress((work/"latest.json").read_bytes(),compresslevel=6,mtime=0))
            arms[arm]={"selected_index":selected,"after":after,"local_gate":bool(gate["promote"] and peer_ok),"maat":gate,"peer_nonregression":peer_ok,"gradient_updates":len(traces),"optimizer_inherited_steps":offset,"trace":traces,"tensor_sha256":r.tensors(model),"archive":arc.name,"archive_sha256":pop.c.filehash(arc),"manifest_sha256":cr["manifest_sha256"],"cpu_seconds":time.process_time()-started}
        effects={}
        control=arms[ARMS[0]]
        for arm in ARMS[1:]:
            v=arms[arm];idx=v["selected_index"]
            effects[arm]={"selected_held_gain_vs_own":(control["after"]["registry_held"][idx]-v["after"]["registry_held"][idx])/base["registry_held"][idx],"common_held_gain_vs_own":statistics.mean((x-y)/z for x,y,z in zip(control["after"]["registry_held"],v["after"]["registry_held"],base["registry_held"]))}
        results[a]={"base":base,"arms":arms,"effects":effects,"ranked_minus_random_common_held_gain":effects[ARMS[2]]["common_held_gain_vs_own"]-effects[ARMS[1]]["common_held_gain_vs_own"]}
        print("R74_AGENT",a,json.dumps({"effects":effects,"gates":{k:v["local_gate"] for k,v in arms.items()}},sort_keys=True),flush=True)
    result=seal({"schema":"janus.population.knowledge.r74.result.v1","run":plan["run"],"plan_sha256":plan["sha256"],"parent":TARGET,"agents":results,"gradient_updates":sum(v["gradient_updates"] for a in results.values() for v in a["arms"].values()),"ranking_gradient_probes":14,"scope":"held top-level fields of selected historical documents; related sections may overlap semantically; not independently acquired skill or learned ranking; one seed, fixed pool","production_promotion":False,"resident_admission":False,"independent_ego":False,"authority":False,"gs_delta":0})
    need(result["gradient_updates"]==72 and pop.head()["sha256"]==TARGET,"R74_RESULT")
    pop.write(OUT/"result.json",result)
    print("R74_RESULT",result["sha256"],flush=True)
def verify():
    plan=pop.check(pop.read(OUT/"plan.json"));result=pop.check(pop.read(OUT/"result.json"))
    need(result["plan_sha256"]==plan["sha256"] and result["run"]==plan["run"]==os.environ["GITHUB_RUN_ID"] and result["gradient_updates"]==72 and pop.head()["sha256"]==TARGET,"R74_CUSTODY")
    DEST.mkdir(parents=True,exist_ok=False)
    for a,row in result["agents"].items():
        for arm,v in row["arms"].items():
            arc=OUT/v["archive"];need(pop.c.filehash(arc)==v["archive_sha256"],"R74_ARCHIVE")
            work=OUT/("cold-"+a+"-"+arm);work.mkdir()
            raw=gzip.decompress(arc.read_bytes());need(len(raw)<=pop.c.MAX_FILE,"R74_SIZE")
            (work/"latest.json").write_bytes(raw)
            m=pop.read(work/"latest.json")["manifest"];s,m=pop.c.read(work,m["identity"],v["manifest_sha256"])
            need(m["identity"]["plan"]==plan["sha256"] and m["identity"]["agent"]==a and m["identity"]["arm"]==arm and s["trace"]==v["trace"] and [z["batch_sha256"] for z in s["trace"]]==[z[arm] for z in plan["batch_hashes"][a]],"R74_COLD_BIND")
            model=n.JanusTinyTransformer(n.JanusModelConfig.from_dict(m["identity"]["config"]));model.load_state_dict(s["model"],strict=True)
            need(r.tensors(model)==v["tensor_sha256"] and all(z["step"].item()==48 for z in s["optimizer"]["state"].values()),"R74_COLD_TENSOR")
            (DEST/arc.name).write_bytes(arc.read_bytes())
    pop.write(DEST/"plan.json",plan);pop.write(DEST/"result.json",result)
    print("R74_COLD_RESTORE=6/6",flush=True)
if __name__=="__main__":
    import sys
    if len(sys.argv)>1:verify()
    else:main()
