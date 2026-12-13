"""ARCHITECTURE OF LOVE R1: owner-authorized, bounded local care assay.
Real inherited agents and real corpus; no external actions, no production promotion.
A frozen donor receives no training objective or reward. This does not establish
voluntary donor agency, subjective experience, or altruism.
"""
import copy,json,math,os,time
from pathlib import Path
import torch
import torch.nn.functional as F
from tools import demiurge_population_r7 as pop, demiurge_agent_r52a as p, demiurge_agent_r53 as r, conductor_agent_causal_symbiosis_r54c as sym
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal
ROOT=Path("demiurge/conductor/state/AGAPE_LOVE_R1")
OUT=Path("runtime/agape-love-r1")
STEPS=8
SEED=62001
LR=1.5e-5
MAX_QUERIES=2

def need(ok,reason):
    if not ok:raise ValueError(reason)

def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","LOVE_SCOPE")
    run=os.environ["GITHUB_RUN_ID"];need(run.isdecimal(),"LOVE_RUN")
    head=pop.head();need(head is not None,"LOVE_PARENT")
    dest=ROOT/head["sha256"]
    if (dest/"result.json").exists():
        print("LOVE_ALREADY_MEASURED",pop.check(pop.read(dest/"result.json"))["sha256"]);return
    need(not dest.exists(),"LOVE_PARTIAL_PRIOR")
    pop.c.configure();torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=False);p.OUT=OUT
    datasets={a:p.build(a) for a in p.AGENTS}
    pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"LOVE_CORPUS")
    train={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="train"}
    held={v["clean_sha256"] for _,m in datasets.values() for v in m["records"] if v["split"]=="holdout"}
    need(not train&held,"LOVE_SPLIT")
    parents={};thresholds={}
    for a in p.AGENTS:
        entry=head["agents"][a]["working"];root=OUT/(a+"-parent")
        m,manifest,state=pop.unpack(pop.ROOT,entry,root)
        need(sum(v.numel() for v in m.parameters())==446208,"LOVE_PARAMS")
        parents[a]=(m,manifest,state,root,entry)
        thresholds[a]=sym.demand(m,datasets[a],SEED+10)[0]
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    plan=seal({"schema":"janus.agape.love.r1.plan.v1","run":run,"parent":head["sha256"],"source":os.environ["GITHUB_SHA"],"agents":{a:parents[a][4]["tensor_sha256"] for a in p.AGENTS},"thresholds":thresholds,"arms":["OWN","CARE"],"steps_per_arm":STEPS,"max_requests":MAX_QUERIES,"seed":SEED,"lr":LR,"lambda_cpu":0.001,"mu_anchor":1.0,"recipient_scope":"owner-authorized local research; human consent not inferred","donor_reward":None,"authority":False})
    dest.mkdir(parents=True,exist_ok=False)
    pop.write(dest/"plan.json",plan);print("AGAPE_LOVE_PLAN",plan["sha256"],flush=True)
    base={a:r.evaluate(parents[a][0],datasets,anchor) for a in p.AGENTS}
    result={}
    for a in p.AGENTS:
        peer=next(k for k in p.AGENTS if k!=a)
        parent,manifest,state,root,entry=parents[a]
        donor=parents[peer][0];donor_hash=r.tensors(donor)
        arms={}
        for mode in ("OWN","CARE"):
            n.seed_everything(SEED)
            model=copy.deepcopy(parent).train()
            opt=torch.optim.AdamW(model.parameters(),lr=state["optimizer"]["param_groups"][0]["lr"],weight_decay=.01)
            rng=torch.Generator().manual_seed(SEED+1)
            offset=pop.c.inherit_optimizer(root,manifest["identity"],manifest["sha256"],model,opt,rng,alpha=1.,beta=1.)
            need(offset>0,"LOVE_OPTIMIZER_INHERIT")
            opt.param_groups[0]["lr"]=LR
            batch_rng=torch.Generator().manual_seed(SEED+2)
            trace=[];requests=accepted=0;donor_cpu=0.;start=time.process_time()
            for i in range(STEPS):
                n.seed_everything(SEED+100+i)
                x,y=n.batch_from(datasets[a][0][0],12,model.config.context_length,batch_rng)
                logits,loss=model(x,y);deficit=float(loss.detach())
                requested=mode=="CARE" and requests<MAX_QUERIES and deficit>thresholds[a]
                coefficient=0.;gain=None;cos=None
                if requested:
                    requests+=1;tick=time.process_time()
                    with torch.no_grad():
                        teacher=donor(x)[0]
                    donor_cpu+=time.process_time()-tick
                    with torch.no_grad():
                        reference=parent(x)[0]
                        improvement=sym.old.tokenloss(reference,y)-sym.old.tokenloss(teacher,y)
                        mask=improvement>.1;gain=float(improvement.mean())
                    if mask.any() and gain>0:
                        kl=F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(teacher,dim=-1),reduction="none").sum(-1)[mask].mean()
                        params=tuple(model.parameters())
                        u=torch.autograd.grad(loss,params,retain_graph=True)
                        v=torch.autograd.grad(kl,params,retain_graph=True)
                        dot=sum(float((s.detach().double()*t.detach().double()).sum()) for s,t in zip(u,v))
                        un=sum(float(s.detach().double().square().sum()) for s in u)**.5
                        vn=sum(float(t.detach().double().square().sum()) for t in v)**.5
                        cos=dot/max(un*vn,1e-30)
                        if dot>0:
                            coefficient=min(.25,.1*un/max(vn,1e-30));loss=loss+coefficient*kl;accepted+=1
                value=n.maat_guarded_step(model,opt,logits,loss,i+1)
                trace.append({"step":i+1,"batch":pop.c.batch_digest(x,y),"requested":requested,"gain":gain,"cosine":cos,"coefficient":coefficient,"loss":value})
            cpu=time.process_time()-start
            need(all(z["step"].item()==offset+STEPS for z in opt.state.values()),"LOVE_OPTIMIZER_STEPS")
            need(r.tensors(donor)==donor_hash and r.tensors(parent)==entry["tensor_sha256"],"LOVE_FROZEN_PARENT")
            after=r.evaluate(model,datasets,anchor)
            need(all(math.isfinite(z) and z>0 for z in after.values()),"LOVE_FINITE")
            gate=n.promotion_gate(candidate_loss=after[a],incumbent_loss=base[a][a],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=base[a]["anchor"])
            arms[mode]={"trace":trace,"optimizer_offset":offset,"updates":STEPS,"tensor":r.tensors(model),"after":after,"gate":gate,"requests":requests,"accepted":accepted,"donor_cpu_seconds":donor_cpu,"cpu_seconds":cpu}
        own,care=arms["OWN"],arms["CARE"]
        need([x["batch"] for x in own["trace"]]==[x["batch"] for x in care["trace"]] and own["optimizer_offset"]==care["optimizer_offset"],"LOVE_MATCH")
        benefit=(own["after"][a]-care["after"][a])/base[a][a]
        risk=max(0.,(care["after"]["anchor"]-base[a]["anchor"])/base[a]["anchor"])
        cost=care["donor_cpu_seconds"]/max(own["cpu_seconds"],1e-9)
        score=benefit-plan["lambda_cpu"]*cost-plan["mu_anchor"]*risk
        passed=care["accepted"]>0 and benefit>0 and score>0 and care["gate"]["promote"] and care["after"][peer]<=base[a][peer]*1.0005
        result[a]={"donor":peer,"base":base[a],"arms":arms,"benefit":benefit,"donor_cost_fraction":cost,"anchor_risk_proxy":risk,"score":score,"screen":"PASS" if passed else "FAIL","autonomy_verified":None,"donor_reward":None}
    need(pop.head()["sha256"]==head["sha256"],"LOVE_HEAD_CHANGED")
    report=seal({"schema":"janus.agape.love.r1.result.v1","run":run,"plan":plan["sha256"],"parent":head["sha256"],"agents":result,"optimizer_updates":sum(v["updates"] for z in result.values() for v in z["arms"].values()),"screen":"PASS" if all(v["screen"]=="PASS" for v in result.values()) else "FAIL","authority":False,"production_promotion":False,"gs_delta":0,"limits":["one seed and historical real corpus","donor is frozen; no learned donor choice","anchor risk is not a measure of subjective autonomy","no candidate weights admitted or archived","no subjective love claim"]})
    pop.write(dest/"result.json",report);print("AGAPE_LOVE_RESULT",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
