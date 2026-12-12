"""R2B: new matched gradients, document-blind transfer predictor, shadow only."""
import copy, importlib.util, json, math, os, statistics, subprocess, time
from pathlib import Path
import torch
from tools import conductor_anti_dominance_r2 as a2, demiurge_population_r7 as pop, demiurge_agent_r52a as p, demiurge_agent_r53 as r, population_knowledge_r74 as q
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal, verified
OUT=Path("runtime/adh-r2b")
DEST=Path("demiurge/conductor/state/R2B_ANTI_DOMINANCE")/a2.SOURCE
SEEDS=(91231,91232)
STEPS=8
LR=1.5e-5
def need(ok,msg):
    if not ok: raise ValueError(msg)
def mean(x): return statistics.mean(x)
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R2B_SCOPE")
    if (DEST/"result.json").exists():
        v=pop.check(pop.read(DEST/"result.json"));print("R2B_ALREADY_EXAMINED",v["sha256"]);return
    predecessor=pop.check(pop.read(a2.DEST/a2.SOURCE/"result.json"))
    need(predecessor["source_seal"]==a2.SOURCE,"R2B_PREDECESSOR")
    # Negative R2A is retained; this separately registered transfer diagnostic
    # may run even after FAIL, never authorizes a resource allocation.
    pop.c.configure();OUT.mkdir(parents=True,exist_ok=False);p.OUT=OUT
    torch.set_num_threads(1);torch.manual_seed(91233)
    _,groups=a2.data()
    tr=[z for g in groups if g["shard"] in a2.TRAIN for z in g["cases"]]
    need(len(tr)==768,"R2B_TRAIN")
    x=torch.tensor([z["x"][:7] for z in tr],dtype=torch.float64)
    y=torch.tensor([z["y"] for z in tr],dtype=torch.float64)
    xm=x.mean(0);xs=x.std(0,unbiased=False).clamp_min(1e-8);ym=y.mean();ys=y.std(unbiased=False).clamp_min(1e-8)
    x=(x-xm)/xs;yn=(y-ym)/ys
    pred=torch.nn.Sequential(torch.nn.Linear(7,12),torch.nn.Tanh(),torch.nn.Linear(12,1)).double()
    opt=torch.optim.AdamW(pred.parameters(),lr=.01,weight_decay=.001)
    initial=[v.detach().clone() for v in pred.parameters()];rng=torch.Generator().manual_seed(91234);updates=0
    for epoch in range(40):
        for ix in torch.randperm(len(x),generator=rng).split(64):
            opt.zero_grad(set_to_none=True);loss=(pred(x[ix]).flatten()-yn[ix]).square().mean()
            need(torch.isfinite(loss).item(),"R2B_PRED_LOSS");loss.backward()
            need(all(v.grad is not None and torch.isfinite(v.grad).all().item() for v in pred.parameters()),"R2B_PRED_GRAD")
            opt.step();updates+=1
    need(updates==480 and any(not torch.equal(u,v) for u,v in zip(initial,pred.parameters())),"R2B_PRED_UPDATES")
    xa=torch.cat([torch.ones((len(x),1),dtype=x.dtype),x],1)
    reg=torch.eye(8,dtype=x.dtype);reg[0,0]=0.
    beta=torch.linalg.solve(xa.T@xa+reg,xa.T@yn)
    agent_mean={a:mean([z["y"] for z in tr if z["agent"]==a]) for a in p.AGENTS}
    def forecast(f,a):
        xx=(torch.tensor(f,dtype=torch.float64)-xm)/xs
        with torch.no_grad():return {"MLP":float(pred(xx).item()*ys+ym),"RIDGE":float((torch.cat([torch.ones(1,dtype=xx.dtype),xx])@beta)*ys+ym),"AGENT_MEAN":agent_mean[a]}
    weights=seal({"schema":"janus.adh.r2b.predictor.v1","weights":{k:v.detach().tolist() for k,v in pred.state_dict().items()},"xm":xm.tolist(),"xs":xs.tolist(),"ym":float(ym),"ys":float(ys),"ridge":beta.tolist(),"agent_mean":agent_mean,"updates":updates,"source":a2.SOURCE,"authority":False})
    pop.write(OUT/"predictor.json",weights)
    # Reuse the reviewed original GENESIS typed compiler, pinned checkout.
    compiler=Path("genesis-adh-r2b/tools/population_knowledge_r74.py")
    need(subprocess.check_output(["git","-C","genesis-adh-r2b","rev-parse","HEAD"],text=True).strip()=="bb3a8c17a73e8c6bdb248b7c2ace3b5626a4c5db","R2B_GENESIS")
    spec=importlib.util.spec_from_file_location("genesis_adh",compiler);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    pool=mod.compile_pool(Path("registry-adh-r2b"))[:4];docs=[];sources=[]
    for i,v in enumerate(pool):
        t=OUT/f"doc-{i}-train.txt";h=OUT/f"doc-{i}-held.txt"
        docs.append((q.tokens(v["train"],t),q.tokens(v["held"],h)))
        sources.append({**{k:z for k,z in v.items() if k not in ("train","held")},"train_sha256":pop.c.filehash(t),"held_sha256":pop.c.filehash(h)})
    prior=pop.check(pop.read(Path("janus_model/state/population-r78")/q.TARGET/"plan.json"))
    need(not {v["source_sha256"] for v in sources}&{v["source_sha256"] for v in prior["eligible_sources"]},"R2B_NOVEL_SOURCE")
    head=pop.head();need(head["sha256"]==q.TARGET,"R2B_PARENT")
    datasets={a:p.build(a) for a in p.AGENTS}
    pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R2B_CORPUS")
    anchor=n.tokens(n.DEFAULT_ANCHOR);held=[v[1] for v in docs];plans=[];jobs=[]
    for a in p.AGENTS:
        entry=head["agents"][a]["working"];root=OUT/(a+"-parent")
        parent,m,state=pop.unpack(pop.ROOT,entry,root);base=q.assess(parent,datasets,anchor,held)
        need(sum(v.numel() for v in parent.parameters())==446208,"R2B_PARAMS")
        for seed in SEEDS:
            g=torch.Generator().manual_seed(seed+1);bank=[]
            for i in range(STEPS):
                common=q.batch(datasets[a][0][0],8,parent.config.context_length,g)
                extra=q.batch(datasets[a][0][0],4,parent.config.context_length,g)
                replacements=[extra]+[q.batch(v[0],4,parent.config.context_length,torch.Generator().manual_seed(seed+200+i)) for v in docs]
                bank.append([(torch.cat((common[0],u)),torch.cat((common[1],v))) for u,v in replacements])
            candidates=[]
            for arm in range(5):
                n.seed_everything(seed);child=copy.deepcopy(parent).train()
                o=torch.optim.AdamW(child.parameters(),lr=state["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
                rg=torch.Generator().manual_seed(seed)
                offset=pop.c.inherit_optimizer(root,m["identity"],m["sha256"],child,o,rg,alpha=1.,beta=1.)
                need(offset==36,"R2B_INHERIT");o.param_groups[0]["lr"]=LR
                trace=[];start=time.process_time()
                for step in range(2):
                    xx,yy=bank[step][arm];logits,loss=child(xx,yy);v=n.maat_guarded_step(child,o,logits,loss,step+1)
                    trace.append({"step":step+1,"batch_sha256":pop.c.batch_digest(xx,yy),"loss_hex":v.hex()})
                candidates.append({"model":child,"optimizer":o,"trace":trace,"cpu":time.process_time()-start})
            b=[float.fromhex(v["loss_hex"]) for v in candidates[0]["trace"]];forecasts=[]
            for c in candidates[1:]:
                e=[float.fromhex(v["loss_hex"]) for v in c["trace"]]
                forecasts.append(forecast([*b,*e,e[0]-b[0],e[1]-b[1],float(a=="SCOUT_GENESIS_17")],a))
            choices={k:max(range(4),key=lambda i:forecasts[i][k]) for k in forecasts[0]}
            plan={"agent":a,"seed":seed,"parent_tensor":entry["tensor_sha256"],"early_traces":[c["trace"][:] for c in candidates],
                  "early_tensors":[r.tensors(c["model"]) for c in candidates],"forecasts":forecasts,"choices":choices,
                  "batch_hashes":[[pop.c.batch_digest(*xy) for xy in row] for row in bank]}
            plans.append(plan);jobs.append((a,seed,entry,base,bank,candidates))
    frozen=seal({"schema":"janus.adh.r2b.plan.v1","run":os.environ["GITHUB_RUN_ID"],"r2a":predecessor["sha256"],"r2a_screen":predecessor["retrospective_screen"],"predictor":weights["sha256"],"sources":sources,"groups":plans,"authority":False})
    pop.write(OUT/"plan.json",frozen);print("R2B_PRE_CONTINUATION_PLAN",frozen["sha256"],flush=True)
    results=[]
    for plan,(a,seed,entry,base,bank,candidates) in zip(plans,jobs):
        arms=[];peer=next(k for k in p.AGENTS if k!=a)
        for arm,c in enumerate(candidates):
            child=c["model"];o=c["optimizer"];trace=c["trace"];start=time.process_time()
            # Restore deterministic per-step RNG across arms for the continuation.
            for step in range(2,STEPS):
                n.seed_everything(seed+step);xx,yy=bank[step][arm];logits,loss=child(xx,yy);v=n.maat_guarded_step(child,o,logits,loss,step+1)
                trace.append({"step":step+1,"batch_sha256":pop.c.batch_digest(xx,yy),"loss_hex":v.hex()})
            cpu=c["cpu"]+time.process_time()-start;after=q.assess(child,datasets,anchor,held);old=base["protected"];new=after["protected"]
            gate=n.promotion_gate(candidate_loss=new[a],incumbent_loss=old[a],candidate_anchor_loss=new["anchor"],incumbent_anchor_loss=old["anchor"])
            need(all(z["step"].item()==44 for z in o.state.values()),"R2B_OPTIMIZER")
            tensor=r.tensors(child);need(tensor!=entry["tensor_sha256"],"R2B_TENSOR")
            arms.append({"after":after,"trace":trace,"gradient_updates":len(trace),"tensor":tensor,"cpu_seconds":cpu,"local_gate":bool(gate["promote"] and new[peer]<=old[peer]*1.0005)})
        gains=[mean([(u-v)/w for u,v,w in zip(arms[0]["after"]["registry_held"],c["after"]["registry_held"],base["registry_held"])]) for c in arms[1:]]
        results.append({"agent":a,"seed":seed,"base":base,"arms":arms,"gains":gains,"choices":plan["choices"],"uniform_expected_gain":mean(gains)})
    metrics={}
    for k in plans[0]["choices"]:
        metrics[k]={"mae":mean([abs(v[k]-actual) for plan,res in zip(plans,results) for v,actual in zip(plan["forecasts"],res["gains"])]),
            "chosen_gain":mean([res["gains"][res["choices"][k]] for res in results]),
            "local_pass":sum(res["arms"][res["choices"][k]+1]["local_gate"] for res in results)}
    uniform=mean([z["uniform_expected_gain"] for z in results])
    count=sum(v["gradient_updates"] for z in results for v in z["arms"])
    need(count==160 and pop.head()["sha256"]==q.TARGET,"R2B_ACCOUNTING")
    passed=metrics["MLP"]["mae"]<min(metrics[k]["mae"] for k in ("RIDGE","AGENT_MEAN")) and metrics["MLP"]["chosen_gain"]>max(uniform,*(metrics[k]["chosen_gain"] for k in ("RIDGE","AGENT_MEAN"))) and metrics["MLP"]["local_pass"]==len(results)
    result=seal({"schema":"janus.adh.r2b.result.v1","run":frozen["run"],"plan":frozen["sha256"],"predictor":weights["sha256"],"agent_updates":count,"predictor_updates":updates,"groups":results,"metrics":metrics,"uniform_expected_gain":uniform,"screen":"PASS" if passed else "FAIL","authority":False,"production_promotion":False,"independent_ego":False,"gs_delta":0,"limits":["four new measured cohorts, two existing lineages, documents unseen by R2A but previously used in R74","forecasts frozen in same job before continuation, not external timestamp attestation","all arms completed for shadow comparison; no actual resource savings or allocation intervention","no candidate weight archive; predictor weights and actual traces retained","not population dominance or independent capability proof"]})
    DEST.mkdir(parents=True,exist_ok=False)
    for f in ("predictor.json","plan.json"):(DEST/f).write_bytes((OUT/f).read_bytes())
    pop.write(DEST/"result.json",result);print("R2B_RESULT",result["sha256"],json.dumps(metrics),flush=True)
if __name__=="__main__":main()
