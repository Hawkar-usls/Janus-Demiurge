"""R5.4A: test conditional knowledge transfer and learned routing on real data.
Research only. Existing organ integration is not claimed by this experiment.
"""
import copy, json, math, os, statistics, time
from pathlib import Path
import torch
import torch.nn.functional as F
from janus_model import train_registry as n
from tools import demiurge_agent_r52a as p, demiurge_agent_r53 as r
from janus_model.extensions.native_continuity import batch_digest

A,B=p.AGENTS
OUT=Path("runtime/r54")
ARCH=Path("nimb-source/research/nimb_neural_population/agent-r53/48881598842/1")
G2={A:"bd80baa32dabf0e35ff9506242f4a5ee72b1e8453644c9ea5a536456eca39bad",B:"77f274115839bf7bedc5f30ea30c8f0a8d887ba9fe2f50c6418b1d2fd115f217"}
SEEDS=(54001,54002,54003)
def tokenloss(logits,y):
    return F.cross_entropy(logits.transpose(1,2),y,reduction="none")
def features(x):
    return F.one_hot(x,num_classes=258).float().mean(dim=1).double()
@torch.no_grad()
def route_samples(models,datasets,split,seed):
    rows=[]
    for a in (A,B):
        g=torch.Generator().manual_seed(seed)
        for _ in range(8):
            x,y=n.batch_from(datasets[a][0][split],8,models[A].config.context_length,g)
            loss=torch.stack([tokenloss(models[k](x)[0],y).mean(dim=1) for k in (A,B)],dim=1).double()
            rows.append((features(x),loss,a))
    return rows
def routing(models,datasets):
    train=route_samples(models,datasets,0,54101)
    x=torch.cat([z[0] for z in train])
    l=torch.cat([z[1] for z in train])
    x=torch.cat([x,torch.ones((len(x),1),dtype=x.dtype)],1)
    # Fit difference, not identity or repository label. Frozen before holdout.
    w=torch.linalg.solve(x.T@x+0.01*torch.eye(x.shape[1],dtype=x.dtype),x.T@(l[:,1]-l[:,0]))
    out={}
    for a in (A,B):
        rows=[z for z in route_samples(models,{A:datasets[A],B:datasets[B]},1,54102) if z[2]==a]
        v=torch.cat([z[0] for z in rows]); y=torch.cat([z[1] for z in rows])
        v=torch.cat([v,torch.ones((len(v),1),dtype=v.dtype)],1)
        choose=(v@w<0).long()
        out[a]={"n":len(y),"router":float(y.gather(1,choose[:,None]).mean()),
                "fixed_A":float(y[:,0].mean()),"fixed_B":float(y[:,1].mean()),
                "repository_label":float(y[:,0 if a==A else 1].mean()),
                "oracle_posthoc":float(y.min(1).values.mean()),
                "correct_selection":float((choose==y.argmin(1)).double().mean()),
                "chosen_A":int((choose==0).sum()),"chosen_B":int((choose==1).sum())}
    return dict(coefficients=w.tolist(),train_contexts=len(l),label_cost_forwards=2*len(l),inference_model_forwards_per_context=1,results=out)
def train_arm(models,datasets,a,seed,arm):
    peer=B if a==A else A
    n.seed_everything(seed)
    model=copy.deepcopy(models[a]).train()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
    generators={k:torch.Generator().manual_seed(seed+1) for k in (A,B)}
    trace=[]
    for i in range(12):
        source=a if arm=="OWN" or i%2==0 else peer
        x,y=n.batch_from(datasets[source][0][0],12,model.config.context_length,generators[source])
        logits,ce=model(x,y)
        fraction=0.
        # Teacher and frozen recipient always evaluated on identical inputs in mixed arms.
        if arm!="OWN":
            with torch.no_grad():
                teacher=models[peer](x)[0]
                old=models[a](x)[0]
                mask=(tokenloss(old,y)-tokenloss(teacher,y)>0.1)
                fraction=float(mask.float().mean())
            if arm=="SELECTIVE" and mask.any():
                kl=F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(teacher,dim=-1),reduction="none").sum(-1)
                ce=ce+0.25*kl[mask].mean()
        v=n.maat_guarded_step(model,opt,logits,ce,i+1)
        trace.append(dict(source=source,batch=batch_digest(x,y),loss=v,teacher_better_fraction=fraction))
    return model.eval(),trace
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    p.OUT=OUT
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    r.verify(ARCH)
    assert p.sha((ARCH/"report.json").read_bytes())=="799d7ef44a78d0177158be1e2070fe6891582bb2e26fdfe5db1e741d9b6a4835"
    pilot=json.loads(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json").read_bytes())
    datasets={a:p.build(a) for a in (A,B)}
    for a in (A,B):
        assert datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"]
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    models={a:r.load(ARCH/f"{a}-g2.pt",G2[a])[0] for a in (A,B)}
    base={a:r.evaluate(models[a],datasets,anchor) for a in (A,B)}
    routes=routing(models,datasets)
    print("R54_ROUTING="+json.dumps(routes["results"]),flush=True)
    trials=[]; candidates={}
    for a in (A,B):
        peer=B if a==A else A
        for seed in SEEDS:
            arms={}
            for arm in ("OWN","MIXED_CE","SELECTIVE"):
                started=time.monotonic()
                model,trace=train_arm(models,datasets,a,seed,arm)
                after=r.evaluate(model,datasets,anchor)
                gate=n.promotion_gate(candidate_loss=after[a],incumbent_loss=base[a][a],
                                      candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=base[a]["anchor"])
                arms[arm]=dict(after=after,trace=trace,gate=gate,seconds=time.monotonic()-started)
                if arm=="SELECTIVE" and seed==SEEDS[0]:
                    dest=OUT/f"{a}-g3-selective.pt"
                    n.save_checkpoint(dest,model,{"agent_id":a,"generation":3,"parent_sha256":G2[a],"teacher_sha256":G2[peer],"scope":"RESEARCH_ONLY"})
                    candidates[a]=dict(file=dest.name,sha256=p.sha(dest.read_bytes()),tensor_sha256=r.tensors(model),decision="HOLD")
            assert [v["batch"] for v in arms["MIXED_CE"]["trace"]]==[v["batch"] for v in arms["SELECTIVE"]["trace"]]
            delta={k:arms["MIXED_CE"]["after"][k]-arms["SELECTIVE"]["after"][k] for k in base[a]}
            row=dict(agent_id=a,seed=seed,arms=arms,selective_margin=delta)
            trials.append(row)
            print("R54_TRANSFER="+json.dumps({"agent_id":a,"seed":seed,"selective_margin":delta,"gate":arms["SELECTIVE"]["gate"]["promote"]}),flush=True)
    summary={}
    for a in (A,B):
        z=[v for v in trials if v["agent_id"]==a]
        summary[a]={"selective_beats_mixed_own":sum(v["selective_margin"][a]>0 for v in z),
                    "selective_beats_own_only":sum(v["arms"]["SELECTIVE"]["after"][a]<v["arms"]["OWN"]["after"][a] for v in z),
                    "selective_gate_passes":sum(v["arms"]["SELECTIVE"]["gate"]["promote"] for v in z),
                    "mean_selective_margin":{k:statistics.mean(v["selective_margin"][k] for v in z) for k in base[a]}}
    report=dict(schema="janus.demiurge.r54a.symbiosis.v1",run=os.environ["GITHUB_RUN_ID"],source=os.environ["GITHUB_SHA"],
                parents=G2,base=base,routing=routes,trials=trials,summary=summary,candidates=candidates,
                optimizer_updates=216,production_promotion=False,gs_delta=0,authority_delta=0,
                limitations=["same repository documents as pilot","teacher comparisons on training tokens only","mixed control pays same teacher forwards as selective","no equal-total-budget generalist comparison in R5.4A","no native CROFT AGAPE TACHYON AKINATOR GRAF calls","optimizer reset","no independent critic"])
    r.dump(OUT/"report.json",report)
    print("R54_SUMMARY="+json.dumps(summary),flush=True)
if __name__=="__main__":
    main()
