"""R5.4B: protected peer transfer with equal cumulative optimizer-update control.
Native TACHYON historical selector is a frozen diagnostic, not admission.
"""
import copy,json,os,statistics,time
from pathlib import Path
import torch
import torch.nn.functional as F
from janus_model import train_registry as n
from janus_model.extensions.native_continuity import batch_digest
from tools import demiurge_agent_r52a as p, demiurge_agent_r53 as r, demiurge_agent_r54a as old
from tools.tachyon_paired_r45 import choose

OUT=Path("runtime/r54b")
A,B=p.AGENTS
SEEDS=(55001,55002,55003)
def compare_arm(models,datasets,a,seed,transfer):
    peer=B if a==A else A
    n.seed_everything(seed)
    m=copy.deepcopy(models[a]).train()
    opt=torch.optim.AdamW(m.parameters(),lr=3e-5,weight_decay=.01)
    g=torch.Generator().manual_seed(seed+1)
    params=tuple(m.parameters())
    trace=[]
    for i in range(12):
        x,y=n.batch_from(datasets[a][0][0],12,m.config.context_length,g)
        logits,ce=m(x,y)
        with torch.no_grad():
            teacher=models[peer](x)[0]
            baseline=models[a](x)[0]
            mask=old.tokenloss(baseline,y)-old.tokenloss(teacher,y)>0.1
        kd=F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(teacher,dim=-1),reduction="none").sum(-1)
        coeff=0.;dot=0.;cos=0.
        if mask.any():
            kd=kd[mask].mean()
            u=torch.autograd.grad(ce,params,retain_graph=True)
            v=torch.autograd.grad(kd,params,retain_graph=True)
            dot=sum(float((x.detach().double()*y.detach().double()).sum()) for x,y in zip(u,v))
            un=sum(float(x.detach().double().square().sum()) for x in u)**.5
            vn=sum(float(x.detach().double().square().sum()) for x in v)**.5
            cos=dot/max(un*vn,1e-30)
            if transfer and dot>0:
                coeff=min(0.25,0.1*un/max(vn,1e-30))
            loss=ce+coeff*kd
        else:
            loss=ce
        val=n.maat_guarded_step(m,opt,logits,loss,i+1)
        trace.append(dict(batch=batch_digest(x,y),mask_fraction=float(mask.float().mean()),gradient_cosine=cos,coefficient=coeff,loss=val))
    return m.eval(),trace
def main():
    OUT.mkdir(parents=True,exist_ok=True);p.OUT=OUT
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    r.verify(old.ARCH)
    prior=json.loads(Path("prior-r54/report.json").read_bytes())
    assert prior["run"]=="48882505318" and prior["source"]=="99845a833812891ab7c96e5f76d09e31f7aae2cc" and prior["parents"]==old.G2
    pilot=json.loads(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json").read_bytes())
    datasets={a:p.build(a) for a in (A,B)}
    for a in (A,B):
        assert datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"]
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    models={a:r.load(old.ARCH/f"{a}-g2.pt",old.G2[a])[0] for a in (A,B)}
    base={a:r.evaluate(models[a],datasets,anchor) for a in (A,B)}
    forecasts={}
    names=dict(A="OWN",B="MIXED_CE",C="SELECTIVE")
    for a in (A,B):
        hist=[]
        for trial in prior["trials"]:
            if trial["agent_id"]!=a:continue
            hist.append({"arms":{k:{"risk":max(trial["arms"][v]["after"][z]/prior["base"][a][z]-1 for z in (a,"anchor"))} for k,v in names.items()}})
        assert len(hist)==3
        pick,values=choose(hist)
        forecasts[a]=dict(method=names[pick],forecasts={names[k]:v for k,v in values.items()},history_count=len(hist))
    r.dump(OUT/"tachyon-precommit.json",forecasts)
    print("R54B_NATIVE_TACHYON="+json.dumps(forecasts),flush=True)
    # Reconstruct generalist using identical per-domain samples, G1 and G2, then G3.
    parent,_=r.load(p.PARENT,r.PARENT)
    byid={x["agent_id"]:x for x in pilot["results"]}
    general1,_=r.train(parent,datasets,[A,B]*24,52001,{a:byid[a]["batch_sha256"] for a in (A,B)})
    lineage=json.loads((old.ARCH/"report.json").read_bytes())["lineage"]
    general2,_=r.train(general1,datasets,[A,B]*12,53001,{a:[x["batch_sha256"] for x in lineage[a]["updates"]] for a in (A,B)})
    rows=[]
    for seed in SEEDS:
        results={}
        for a in (A,B):
            arms={}
            for name,transfer in (("OWN_MATCHED",False),("PROTECTED_TRANSFER",True)):
                start=time.process_time()
                m,trace=compare_arm(models,datasets,a,seed,transfer)
                after=r.evaluate(m,datasets,anchor)
                gate=n.promotion_gate(candidate_loss=after[a],incumbent_loss=base[a][a],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=base[a]["anchor"])
                arms[name]=dict(after=after,trace=trace,gate=gate,cpu_seconds=time.process_time()-start)
                if transfer and seed==SEEDS[0]:
                    dest=OUT/f"{a}-g3-protected.pt"
                    n.save_checkpoint(dest,m,{"scope":"RESEARCH_ONLY","agent_id":a,"generation":3,"parent_sha256":old.G2[a]})
                    arms[name]["candidate_sha256"]=p.sha(dest.read_bytes())
                    arms[name]["candidate_tensor_sha256"]=r.tensors(m)
            assert [x["batch"] for x in arms["OWN_MATCHED"]["trace"]]==[x["batch"] for x in arms["PROTECTED_TRANSFER"]["trace"]]
            results[a]=arms
        start=time.process_time()
        gen,_=r.train(general2,datasets,[A,B]*12,seed,{a:[x["batch"] for x in results[a]["OWN_MATCHED"]["trace"]] for a in (A,B)})
        universal=r.evaluate(gen,datasets,anchor)
        row=dict(seed=seed,agents=results,universal=universal,universal_cpu_seconds=time.process_time()-start)
        rows.append(row)
        print("R54B_RESULT="+json.dumps({"seed":seed,"universal":universal,"agents":{a:{k:{"after":v["after"],"gate":v["gate"]["promote"],"transfer_steps":sum(t["coefficient"]>0 for t in v["trace"])} for k,v in results[a].items()} for a in (A,B)}}),flush=True)
    report=dict(schema="janus.demiurge.r54b.protected_symbiosis.v1",run=os.environ["GITHUB_RUN_ID"],source=os.environ["GITHUB_SHA"],
                parents=old.G2,prior_run=48882505318,forecast=forecasts,base=base,rows=rows,
                cumulative_optimizer_updates_per_population_or_universal=96,experiment_optimizer_updates=216,
                production_promotion=False,authority_delta=0,gs_delta=0,
                limitations=["matched update count and batch multiset, not matched FLOPs; transfer uses extra teacher forwards and gradient calculations","oracle repository routing for comparison","same pilot documents","three seeds","native TACHYON forecast diagnostic, no causal method selection","other organ integration HOLD","G3 artifact only, not durable admission"])
    r.dump(OUT/"report.json",report)
if __name__=="__main__":main()
