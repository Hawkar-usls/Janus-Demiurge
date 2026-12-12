"""R3.11AD: historical, source-disjoint diagnostic of label-free peer routing.
Fit only on actual training streams. Frozen G3 research agents; no distillation.
All choices are computed without the realized target; scoring happens afterward.
"""
import json,os,sys,time,math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from janus_model import train_registry as n
from janus_model.extensions import temporal_address as t
from janus_model.extensions.native_continuity import batch_digest
from tools import demiurge_agent_r52a as p,demiurge_agent_r53 as r,demiurge_agent_r54a as old
from tools import conductor_agent_causal_symbiosis_r54c as sym
from tools import conductor_intellectual_complementarity_r311ac as ac
ROOT=Path("runtime/predictive-complementarity-r311ad")
FIT_SEED=31104
STEPS=12
THRESHOLD=.1
def need(ok,msg):
    if not ok:raise ValueError(msg)
def write(name,x):
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/name).write_bytes(t.canonical(x)+b"\n")
def features(l1,l2,role):
    a=l1.log_softmax(-1);b=l2.log_softmax(-1)
    pa=a.exp();pb=b.exp();at,ai=pa.topk(2,dim=-1);bt,bi=pb.topk(2,dim=-1)
    ea=-(pa*a).sum(-1);eb=-(pb*b).sum(-1)
    own=torch.stack((at[...,0],at[...,0]-at[...,1],ea,torch.full_like(ea,float(role))),-1)
    dual=torch.cat((own,torch.stack((bt[...,0],bt[...,0]-bt[...,1],eb,
        (ai[...,0]==bi[...,0]).float(),(pa-pb).abs().sum(-1)/2,
        pb.gather(-1,ai[...,:1]).squeeze(-1),pa.gather(-1,bi[...,:1]).squeeze(-1)), -1)),-1)
    return own,dual
def model_record(model):
    return {k:v.detach().tolist() for k,v in model.state_dict().items()}
def main(root):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    ROOT.mkdir(parents=True,exist_ok=True);p.OUT=ROOT
    g2=root/"agent-r53/48881598842/1";g3=root/"agent-r54c/48881598842"
    r.verify(g2);sym.verify(g3)
    report=json.loads((g3/"report.json").read_bytes())
    need(r.hashfile(g3/"report.json")==ac.REPORT and report["parents"]==old.G2,"ARCHIVE")
    pilot=json.loads(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json").read_bytes())
    data={a:p.build(a) for a in p.AGENTS}
    for a in p.AGENTS:
        need(all(data[a][1][k]==pilot["corpora"][a][k] for k in ("head","stream_sha256")),"CORPUS_PIN")
    train={v["clean_sha256"] for _,m in data.values() for v in m["records"] if v["split"]=="train"}
    held={v["clean_sha256"] for _,m in data.values() for v in m["records"] if v["split"]=="holdout"}
    need(not train&held,"SOURCE_OVERLAP")
    ids={a:report["results"][a]["arms"]["DEMAND"]["candidate_sha256"] for a in p.AGENTS}
    models={a:r.load(g3/f"{a}-g3-demand.pt",ids[a])[0] for a in p.AGENTS}
    for m in models.values():m.requires_grad_(False);m.eval()
    plan=t.seal({"schema":"janus.predictive_complementarity.r311ad.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"parents":ids,"source_report":ac.REPORT,"corpora":{a:data[a][1] for a in p.AGENTS},"fit_seed":FIT_SEED,"fit_batches_per_recipient":16,"held_seeds":list(ac.SEEDS),"held_batches_per_seed":8,"batch_size":8,"steps_per_head":STEPS,"lr":.003,"threshold":THRESHOLD,"features":{"own":["recipient max probability","recipient top2 margin","recipient entropy","recipient role"],"dual_extra":["donor max probability","donor top2 margin","donor entropy","top1 agreement","total variation","donor probability of recipient top1","recipient probability of donor top1"]},"target":"recipient token NLL minus donor token NLL; target only for fit and scoring","controls":["OWN","DONOR","CONFIDENCE","TRAIN_MEAN","DUAL_RIDGE","PROBABILITY_MIX","ORACLE_AFTER_LABEL"],"scope":"historical training and held streams, exact-document disjoint but parent exposure and correlated token windows; no new independent cohort","authority":False})
    write("plan.json",plan);print("R311AD_PLAN",plan["sha256"],flush=True)
    def forwards(a,role,x):
        peer=next(z for z in p.AGENTS if z!=a)
        with torch.no_grad():
            l1=models[a](x)[0];l2=models[peer](x)[0];f=features(l1,l2,role)
        return l1,l2,f
    fit=[[],[]];targets=[];roles=[];fit_ids=[]
    for role,a in enumerate(p.AGENTS):
        g=torch.Generator().manual_seed(FIT_SEED)
        for _ in range(16):
            x,y=n.batch_from(data[a][0][0],8,models[a].config.context_length,g)
            l1,l2,f=forwards(a,role,x)
            target=(old.tokenloss(l1,y)-old.tokenloss(l2,y)).flatten()
            for i in range(2):fit[i].append(f[i].reshape(-1,f[i].shape[-1]))
            targets.append(target);roles.append(torch.full_like(target,role,dtype=torch.long));fit_ids.append([a,batch_digest(x,y)])
    target=torch.cat(targets);role_labels=torch.cat(roles)
    means=torch.stack([target[role_labels==k].mean() for k in range(2)])
    heads={};records={};params={};xs=[]
    for name,parts in zip(("OWN_FEATURES","DUAL_FEATURES"),fit):
        x=torch.cat(parts);mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-5);x=(x-mu)/sd
        need(torch.isfinite(x).all().item() and torch.isfinite(target).all().item(),"FIT_FINITE")
        torch.manual_seed(FIT_SEED)
        model=nn.Sequential(nn.Linear(x.shape[-1],8),nn.Tanh(),nn.Linear(8,1))
        opt=torch.optim.AdamW(model.parameters(),lr=.003)
        gen=torch.Generator().manual_seed(FIT_SEED+1)
        losses=[];start=time.monotonic_ns()
        for step in range(STEPS):
            ix=torch.randint(len(target),(1024,),generator=gen)
            pred=model(x[ix]).squeeze(-1);loss=F.mse_loss(pred,target[ix])
            n.maat_guarded_step(model,opt,pred,loss,step+1);losses.append(float(loss.detach()))
        model.eval();heads[name]=(model,mu,sd)
        records[name]={"weights":model_record(model),"mean":mu.tolist(),"scale":sd.tolist(),"losses":losses,"updates":len(losses),"fit_ns":time.monotonic_ns()-start,"parameters":sum(v.numel() for v in model.parameters())}
        xs.append(x)
    z=torch.cat((xs[1],torch.ones(len(target),1)),dim=1).double()
    reg=torch.eye(z.shape[1],dtype=torch.float64)*10.;reg[-1,-1]=0
    ridge=torch.linalg.solve(z.T@z+reg,z.T@target.double()).float()
    frozen=t.seal({"schema":"janus.predictive_complementarity.r311ad.frozen.v1","plan_sha256":plan["sha256"],"fit_batches":fit_ids,"fit_positions":len(target),"mean_gain_by_role":means.tolist(),"ridge":ridge.tolist(),"heads":records,"threshold":THRESHOLD,"authority":False})
    write("frozen.json",frozen);print("R311AD_FROZEN",frozen["sha256"],flush=True)
    result={}
    with torch.no_grad():
        for role,a in enumerate(p.AGENTS):
            rows=[]
            for seed in ac.SEEDS:
                g=torch.Generator().manual_seed(seed)
                for _ in range(8):
                    x,y=n.batch_from(data[a][0][1],8,models[a].config.context_length,g)
                    # The evaluation target is not passed to either predictor or routing policy.
                    peer=next(z for z in p.AGENTS if z!=a)
                    start=time.monotonic_ns();l1=models[a](x)[0];own_ns=time.monotonic_ns()-start
                    start=time.monotonic_ns();l2=models[peer](x)[0];donor_ns=time.monotonic_ns()-start
                    start=time.monotonic_ns();f=features(l1,l2,role)
                    predictions={}
                    for name,vec in zip(("OWN_FEATURES","DUAL_FEATURES"),f):
                        m,mu,sd=heads[name];predictions[name]=m((vec-mu)/sd).squeeze(-1)
                    _,mu,sd=heads["DUAL_FEATURES"];zz=(f[1]-mu)/sd
                    predictions["DUAL_RIDGE"]=zz@ridge[:-1]+ridge[-1]
                    predictions["TRAIN_MEAN"]=torch.full_like(predictions["DUAL_RIDGE"],float(means[role]))
                    decisions={name:pred>THRESHOLD for name,pred in predictions.items()}
                    decisions["CONFIDENCE"]=l2.softmax(-1).amax(-1)>l1.softmax(-1).amax(-1)
                    decision_ns=time.monotonic_ns()-start
                    need(all(torch.isfinite(v).all().item() for v in predictions.values()),"FORECAST_FINITE")
                    choice_sha=t.digest({k:v.to(torch.uint8).flatten().tolist() for k,v in decisions.items()})
                    # Only now score against observed next-token labels.
                    loss1=old.tokenloss(l1,y);loss2=old.tokenloss(l2,y);gain=loss1-loss2
                    ok1=l1.argmax(-1)==y;ok2=l2.argmax(-1)==y
                    mix=torch.logaddexp(l1.log_softmax(-1),l2.log_softmax(-1))-math.log(2)
                    mixloss=-mix.gather(-1,y.unsqueeze(-1)).squeeze(-1)
                    scores={}
                    def score(use):
                        return {"nll_sum":float(torch.where(use,loss2,loss1).double().sum()),"correct":int(torch.where(use,ok2,ok1).sum()),"routes":int(use.sum()),"gained_correct":int((use&ok2&~ok1).sum()),"lost_correct":int((use&ok1&~ok2).sum())}
                    scores["OWN"]=score(torch.zeros_like(ok1));scores["DONOR"]=score(torch.ones_like(ok1))
                    for name,use in decisions.items():scores[name]=score(use)
                    scores["ORACLE_AFTER_LABEL"]=score(gain>0)
                    scores["PROBABILITY_MIX"]={"nll_sum":float(mixloss.double().sum()),"correct":int((mix.argmax(-1)==y).sum()),"routes":gain.numel()}
                    errors={name:float((pred-gain).abs().double().sum()) for name,pred in predictions.items()}
                    rows.append({"seed":seed,"batch":batch_digest(x,y),"prediction_mask_sha256":choice_sha,"tokens":gain.numel(),"scores":scores,"mae_sums":errors,"own_ns":own_ns,"donor_ns":donor_ns,"decision_ns":decision_ns})
            count=sum(v["tokens"] for v in rows)
            summaries={k:{"nll":sum(v["scores"][k]["nll_sum"] for v in rows)/count,"correct":sum(v["scores"][k]["correct"] for v in rows),"routes":sum(v["scores"][k]["routes"] for v in rows),"gained_correct":sum(v["scores"][k].get("gained_correct",0) for v in rows) if k!="PROBABILITY_MIX" else None,"lost_correct":sum(v["scores"][k].get("lost_correct",0) for v in rows) if k!="PROBABILITY_MIX" else None} for k in rows[0]["scores"]}
            result[a]={"tokens":count,"scores":summaries,"mae":{k:sum(v["mae_sums"][k] for v in rows)/count for k in predictions},"own_ns":sum(v["own_ns"] for v in rows),"donor_ns":sum(v["donor_ns"] for v in rows),"decision_ns":sum(v["decision_ns"] for v in rows),"rows":rows}
    need(all(r.hashfile(g3/f"{a}-g3-demand.pt")==ids[a] for a in p.AGENTS),"SOURCE_MUTATION")
    out=t.seal({"schema":"janus.predictive_complementarity.r311ad.observation.v1","run":plan["run"],"attempt":plan["attempt"],"plan_sha256":plan["sha256"],"frozen_sha256":frozen["sha256"],"fit_positions":len(target),"gradient_updates":sum(v["updates"] for v in records.values()),"results":result,"actual_transfer":None,"independent_capability_gain":None,"routing_authority":False,"authority":False,"gs_delta":0,"scope":"historical source-disjoint diagnostic; both forwards actually measured for all arms, own-only query savings NOT measured; no live policy or transfer; forecast file sealed locally before scoring"})
    write("observation.json",out)
    print("R311AD_RESULT",json.dumps({"sha256":out["sha256"],"fit_positions":len(target),"updates":out["gradient_updates"],"results":{a:{k:v for k,v in q.items() if k!="rows"} for a,q in result.items()}},sort_keys=True),flush=True)
if __name__=="__main__":main(Path(sys.argv[1]))
