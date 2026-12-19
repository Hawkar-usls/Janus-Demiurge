"""Bounded skill-first acquisition, independent candidate gates and learned routing."""
import argparse,json,os,random,time,copy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from research.mcp_orchestrator.r23d import exam as p
from research.mcp_orchestrator.r23c import exam as c
from research.mcp_orchestrator.r23a import diagnostic as d
from research.mcp_orchestrator.r22 import recovery_exam as e
from research.mcp_orchestrator.r23b import genome as g
from research.mcp_orchestrator.r21.recovery_policy import canonical,seal,sha,verify
from research.mcp_orchestrator.r2 import train_worker as t
SKILLS=("comparison","parity")
MAX_STEPS=1200
BLOCK=200
# Short, balanced answer vocabulary; no computed answers at inference.
# Labels generated only in offline dataset construction.
def dataset(skill,split,level=2):
    seed={"train":401,"dev":402,"cal":403,"test":404}[split]+100*SKILLS.index(skill)+level*1000
    rng=random.Random(seed)
    lo,hi={"train":(0,39),"dev":(40,59),"cal":(60,79),"test":(80,99)}[split]
    n=192 if split=="train" else 40
    rows=[]
    for i in range(n):
        yes=i%2==0;ru=(i//2)%2==0
        if skill=="comparison":
            x=rng.randrange(lo,hi+1);y=rng.randrange(lo,hi+1)
            if x==y:y=lo if x!=lo else hi
            x,y=(max(x,y),min(x,y)) if yes else (min(x,y),max(x,y))
            if split=="train":
                q=(f"{x}>{y}?" if level==0 else f"Число {x} больше {y}?" if ru else f"Is {x} greater than {y}?")
            elif split=="dev":q=f"Верно: {x}>{y}?" if ru else f"True: {x}>{y}?"
            elif split=="cal":q=f"{x} превышает {y}?" if ru else f"Does {x} exceed {y}?"
            else:q=f"{x} строго больше {y}?" if ru else f"Is {x} strictly larger than {y}?"
        else:
            values=[v for v in range(lo,hi+1) if (v%2==0)==yes]
            x=rng.choice(values)
            if split=="train":q=(f"Even {x}?" if level==0 else f"Число {x} чётное?" if ru else f"Is {x} even?")
            elif split=="dev":q=f"Чётное ли {x}?" if ru else f"Even number {x}?"
            elif split=="cal":q=f"{x} делится на два?" if ru else f"Is {x} divisible by two?"
            else:q=f"У {x} чётность?" if ru else f"Does {x} have even parity?"
        # Level 0 uses English targets with terse English/symbolic prompts.
        if split=="train" and level==0:ru=False
        r={"group":"rules","lang":"ru" if ru else "en","prompt":("Вопрос: "+q+"\nОтвет:" if ru else "Q: "+q+"\nA:"),"expected":("да" if yes else "нет") if ru else ("yes" if yes else "no"),"skill":skill,"split":split}
        t.encode(r);rows.append(r)
    # Repeated prompts are not independent observations; deduplicate.
    unique={r["prompt"]:r for r in rows}
    return list(unique.values())
def balanced(rows):
    counts={}
    for r in rows:
        k=r["lang"]+":"+r["expected"];counts[k]=counts.get(k,0)+1
    return counts
def metrics(rows):
    counts={}
    for r in rows:
        k=r["lang"]+":"+r["expected"];a=counts.setdefault(k,[0,0]);a[0]+=int(r["correct"]);a[1]+=1
    return {"n":len(rows),"correct":sum(r["correct"] for r in rows),"groups":counts,"min_group_accuracy":min((v[0]/v[1] for v in counts.values()),default=0),"nll":sum(r["answer_nll"] for r in rows)/max(1,len(rows))}
def ready(stats):return stats["n"]>=16 and len(stats["groups"])==4 and stats["correct"]/stats["n"]>=.70 and stats["min_group_accuracy"]>=.50
def train_router(prior,model,cal,baseline,active):
    x=p.features(prior,cal)
    y=torch.tensor([float(b["correct"] and not a["correct"]) for a,b in zip(baseline,active)],dtype=torch.float64)
    pos=int(y.sum())
    if pos<4 or len(y)-pos<4:return None,{"status":"HOLD_CALIBRATION","positive":pos,"negative":len(y)-pos,"updates":0}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(202612063101);router=nn.Sequential(nn.Linear(128,32),nn.Tanh(),nn.Linear(32,1)).double()
    opt=torch.optim.AdamW(router.parameters(),lr=.01,foreach=False,fused=False)
    weight=torch.where(y>0,torch.full_like(y,(len(y)-pos)/pos),torch.ones_like(y))
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        loss=F.binary_cross_entropy_with_logits(router(x).flatten(),y,weight=weight);loss.backward();opt.step()
    router.eval()
    return router,{"status":"TRAINED","positive":pos,"negative":len(y)-pos,"updates":200,"threshold":.8}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);ap.add_argument("--skill",choices=SKILLS,required=True);args=ap.parse_args()
    d.configure("fp64");out=args.out;out.mkdir(parents=True,exist_ok=False)
    prior,source,archived,oldopt,firstopt=p.load(args.archive)
    frozen=p.protect(prior,oldopt,firstopt)
    oldtrain=t.make_rows("train");oldtest=t.make_rows("test");fresh=t.make_fresh({r["prompt"] for r in oldtrain+oldtest})
    protected_rows=oldtest+fresh
    protected_base=t.gen_eval(prior,protected_rows)
    assert [r["correct"] for r in protected_base]==[r["correct"] for k in ("prior","fresh") for r in archived[k]["active"]]
    assert sum(r["correct"] for r in protected_base)==23
    levels=[dataset(args.skill,"train",i) for i in range(3)]
    dev=dataset(args.skill,"dev");cal=dataset(args.skill,"cal");test=dataset(args.skill,"test")
    # Other skill and old tasks are negative-domain router calibration, not training.
    other=next(s for s in SKILLS if s!=args.skill)
    cal=cal+dataset(other,"cal")+oldtrain[::8]
    test=test+dataset(other,"test")
    train_ids={r["prompt"] for level in levels for r in level}
    evalsets=[{r["prompt"] for r in rows} for rows in (dev,cal,test,protected_rows)]
    assert all(not train_ids&s for s in evalsets)
    assert all(not a&b for i,a in enumerate(evalsets) for b in evalsets[i+1:])
    replay=[r for i,r in enumerate(oldtrain) if i%8!=0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(202612063102);model=p.Grow(prior)
        # A larger isolated residual head. Zero final projection preserves function.
        model.extra=nn.Sequential(nn.Linear(128,128),nn.Tanh(),nn.Linear(128,258)).double()
        nn.init.zeros_(model.extra[-1].weight);nn.init.zeros_(model.extra[-1].bias)
    initial=c.probe(prior,model,protected_rows+test);assert initial["exact"]==initial["n"]
    params=tuple(model.extra.parameters());opt=torch.optim.AdamW(params,lr=.002,foreach=False,fused=False)
    rng=random.Random(202612063103);history=[];trace=[];steps=0;best=None;best_score=(-1,-1.,-1.)
    start=time.process_time()
    for block in range(MAX_STEPS//BLOCK):
        level=min(block//2,2)
        model.train()
        for _ in range(BLOCK):
            batch=[rng.randrange(len(levels[level])) for _ in range(12)]
            rb=[rng.randrange(len(replay)) for _ in range(4)]
            x,y=t.make_batch(levels[level],batch,True);rx,ry=t.make_batch(replay,rb,True)
            opt.zero_grad(set_to_none=True);_,loss=model(x,y);kl=p.distill(model,prior,rx,ry)
            total=loss+.5*kl;assert torch.isfinite(total)
            total.backward();assert all(v.grad is None for v in prior.parameters());opt.step();steps+=1
            trace.append({"step":steps,"level":level,"batch":sha(batch),"replay":sha(rb),"loss":float(loss.detach()).hex(),"kl":float(kl.detach()).hex()})
        model.eval();stats=metrics(t.gen_eval(model,dev))
        forecast="READY_CANDIDATE" if ready(stats) and level==2 else "CONTINUE_BOUNDED"
        history.append({"steps":steps,"level":level,"dev":stats,"forecast":forecast})
        score=(stats["correct"],stats["min_group_accuracy"],-stats["nll"])
        if level==2 and score>best_score:
            best_score=score;best={"adapter":d.tensor_tree(model.extra.state_dict()),"optimizer":d.tensor_tree(opt.state_dict()),"rng":rng.getstate(),"torch_rng":torch.get_rng_state().clone(),"steps":steps,"trace_sha256":sha(trace),"dev":stats}
        if forecast=="READY_CANDIDATE":break
    assert best is not None
    model.extra.load_state_dict(best["adapter"],strict=True);opt.load_state_dict(best["optimizer"])
    model.eval()
    acquisition=ready(best["dev"])
    old_cal=t.gen_eval(prior,cal);new_cal=t.gen_eval(model,cal)
    router,router_report=(train_router(prior,model,cal,old_cal,new_cal) if acquisition else (None,{"status":"HOLD_SKILL_NOT_READY","positive":sum(b["correct"] and not a["correct"] for a,b in zip(old_cal,new_cal)),"updates":0}))
    allrows=protected_rows+test
    base=protected_base+t.gen_eval(prior,test)
    active=t.gen_eval(model,allrows)
    if router is None:chosen=base;route={"activated":0,"fallback":len(allrows),"probabilities":[]}
    else:chosen,route=p.routed(prior,router,allrows,base,active)
    # p.routed uses 0.7; implement the predeclared 0.8 threshold here.
    if router is not None:
        probs=route["probabilities"];sel=[q>=.8 for q in probs]
        chosen=[b if yes else a for yes,a,b in zip(sel,base,active)]
        route={"activated":sum(sel),"fallback":len(sel)-sum(sel),"probabilities":probs}
    n=len(protected_rows);target=[i for i,r in enumerate(test) if r["skill"]==args.skill]
    otheridx=[i for i,r in enumerate(test) if r["skill"]!=args.skill]
    ac=c.compare(base[:n],active[:n]);rc=c.compare(base[:n],chosen[:n])
    skillbase=[base[n+i] for i in target];skillactive=[active[n+i] for i in target];skillrouted=[chosen[n+i] for i in target]
    othercmp=c.compare([base[n+i] for i in otheridx],[chosen[n+i] for i in otheridx])
    target_cmp=c.compare(skillbase,skillrouted);test_metric=metrics(skillactive)
    passed=acquisition and ready(test_metric) and router is not None and rc["lost"]==0 and rc["after_nll"]<=rc["before_nll"] and othercmp["lost"]==0 and target_cmp["lost"]==0 and target_cmp["won"]>=1
    model.enabled=False;disabled=c.probe(prior,model,allrows);assert disabled["exact"]==disabled["n"]
    assert p.protect(prior,oldopt,firstopt)==frozen and e.sha256_file(e.PROMOTED)==g.PARENT
    model.enabled=True
    state={"parent_manifest":p.SOURCE,"skill":args.skill,"best":best,"final_route":"parent_only","router":None if router is None else d.tensor_tree(router.state_dict()),"history":history}
    tree,raw=g.pack(state);m=seal({"schema":"janus.intelligence.genome.skill.v1","parent_manifest":p.SOURCE,"base_sha256":g.PARENT,"skill":args.skill,"tree":tree,"payload_sha256":g.digest(raw),"payload_bytes":len(raw),"production_authority":False})
    g.save(out/"genome.json",canonical(m)+b"\n");g.save(out/"tensors.bin",raw)
    assert g.pack(g.unpack(m["tree"],g.read(out/"tensors.bin")))==(tree,raw)
    outputs={"base":base,"active":active,"routed":chosen,"route":route,"calibration":{"base":old_cal,"active":new_cal},"history":history,"training_trace":trace}
    g.save(out/"outputs.json",canonical(outputs)+b"\n")
    r=seal({"schema":"janus.mcp.r23e.exam","run":int(os.environ["GITHUB_RUN_ID"]),"attempt":int(os.environ["GITHUB_RUN_ATTEMPT"]),"head":os.environ["WORKER_COMMIT"],"skill":args.skill,"genome":m["sha256"],"parent_manifest":p.SOURCE,"steps":steps,"selected_step":best["steps"],"max_steps":MAX_STEPS,"history":history,"train_sizes":[len(x) for x in levels],"dev_size":len(dev),"cal_size":len(cal),"test_target_size":len(target),"test_other_size":len(otheridx),"parent_correct":23,"acquisition_dev_pass":acquisition,"acquisition_test":test_metric,"acquisition_test_pass":ready(test_metric),"router":router_report,"route":{"activated":route["activated"],"fallback":route["fallback"]},"active_protected":ac,"routed_protected":rc,"routed_other":othercmp,"routed_target":target_cmp,"initial":initial,"disabled":disabled,"protected_exact":True,"functional_gate":passed,"cpu_seconds":time.process_time()-start,"fingerprint":d.fingerprint("fp64"),"outputs_sha256":g.digest(g.read(out/"outputs.json")),"production_authority":False,"gs_credit":0})
    g.save(out/"report.json",canonical(r)+b"\n");print("MCP_R23E_REPORT="+canonical(r).decode(),flush=True)
if __name__=="__main__":main()
