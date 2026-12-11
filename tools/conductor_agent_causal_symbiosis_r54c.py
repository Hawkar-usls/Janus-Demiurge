"""Live CONDUCTOR resident learning: bounded demand-based assistance.
Original AGAPE advisory is not authority; no production promotion.
"""
import copy,json,os,sys,time,math,statistics
from pathlib import Path
import torch
import torch.nn.functional as F
from janus_model import train_registry as n
from janus_model.extensions.native_continuity import batch_digest
from tools import demiurge_agent_r52a as p,demiurge_agent_r53 as r,demiurge_agent_r54a as old
from tools.tachyon_paired_r45 import choose

A,B=p.AGENTS
OUT=Path("runtime/r54c")
SEED=56001
MAX_QUERIES=3
def demand(model,dataset,seed):
    # Calibration comes from the training stream only. No target test outcomes.
    g=torch.Generator().manual_seed(seed)
    values=[]
    with torch.no_grad():
        for _ in range(12):
            x,y=n.batch_from(dataset[0][0],12,model.config.context_length,g)
            logits,_=model(x)
            values.append(float(old.tokenloss(logits,y).mean()))
    return sorted(values)[9],values

def run_arm(models,datasets,a,threshold,mode):
    peer=B if a==A else A
    n.seed_everything(SEED)
    model=copy.deepcopy(models[a]).train()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
    g=torch.Generator().manual_seed(SEED+1)
    params=tuple(model.parameters())
    rows=[]; queries=0; accepted=0; start=time.process_time()
    for i in range(12):
        x,y=n.batch_from(datasets[a][0][0],12,model.config.context_length,g)
        logits,ce=model(x,y)
        deficit=float(ce.detach())
        request=queries<MAX_QUERIES and (mode=="DEMAND" and deficit>threshold or mode=="FIXED" and i in (2,6,10))
        coeff=0.; benefit=None; cosine=None
        if request:
            queries+=1
            with torch.no_grad():
                teacher=models[peer](x)[0]
                reference=models[a](x)[0]
                gain=old.tokenloss(reference,y)-old.tokenloss(teacher,y)
                mask=gain>0.1
                benefit=float(gain.mean())
            if mask.any():
                kl=F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(teacher,dim=-1),reduction="none").sum(-1)[mask].mean()
                u=torch.autograd.grad(ce,params,retain_graph=True)
                v=torch.autograd.grad(kl,params,retain_graph=True)
                dot=sum(float((s.detach().double()*t.detach().double()).sum()) for s,t in zip(u,v))
                un=sum(float(s.detach().double().square().sum()) for s in u)**.5
                vn=sum(float(t.detach().double().square().sum()) for t in v)**.5
                cosine=dot/max(un*vn,1e-30)
                if dot>0 and benefit>0:
                    coeff=min(0.25,0.1*un/max(vn,1e-30))
                    ce=ce+coeff*kl
                    accepted+=1
        loss=n.maat_guarded_step(model,opt,logits,ce,i+1)
        rows.append(dict(step=i+1,batch=batch_digest(x,y),deficit=deficit,requested=request,peer_gain=benefit,
                         gradient_cosine=cosine,coefficient=coeff,loss=loss))
    return model.eval(),dict(trace=rows,queries=queries,accepted=accepted,cpu_seconds=time.process_time()-start,
                             teacher_forwards=queries,reference_forwards=queries)

def main():
    OUT.mkdir(parents=True,exist_ok=True);p.OUT=OUT
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    cycle_dir=Path("runtime/conductor-cycle")
    state=json.loads(next(cycle_dir.rglob("JANUS_CONDUCTOR_STATE.json")).read_bytes())
    cycle_id=state["last_cycle_id"]
    matches=list(cycle_dir.rglob(cycle_id+".json"))
    assert len(matches)==1
    receipt=json.loads(matches[0].read_bytes())
    from tools.demiurge_conductor import canonical_sha
    assert canonical_sha(receipt)==state["last_receipt_sha256"]
    assert receipt["final_phase"]=="COMPLETE" and receipt["terminal_reason"]=="JANUS_SELECTED_COMPLETE"
    assert receipt["authority_delta"]==0 and all(z["conclusion"]=="success" for z in receipt["child_runs"])
    assert receipt["repository"]==os.environ["GITHUB_REPOSITORY"]
    lineage=receipt.get("lineage") or {}
    assert lineage.get("run_id")==os.environ["GITHUB_RUN_ID"] and lineage.get("run_attempt")==os.environ["GITHUB_RUN_ATTEMPT"], "HOLD_CYCLE_RECEIPT_REPLAY"
    r.verify(old.ARCH)
    pilot=json.loads(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json").read_bytes())
    history=json.loads(Path("prior-r54b/report.json").read_bytes())
    assert history["run"]=="48884297082" and history["source"]=="89c3cd280fcbbad65d876b852dac6577959cd7a6" and history["parents"]==old.G2
    datasets={a:p.build(a) for a in (A,B)}
    for a in (A,B): assert datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"]
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    models={a:r.load(old.ARCH/f"{a}-g2.pt",old.G2[a])[0] for a in (A,B)}
    base={a:r.evaluate(models[a],datasets,anchor) for a in (A,B)}
    sys.path.insert(0,str(Path("agape-native/agape").resolve()))
    import conductor as agape
    advisory=agape.route(dict(schema=agape.SCHEMA,proposal_id="R54C-"+cycle_id,
                 consent_verified=None,harm_reviewed=None,reversible=True,benefit_evidence_verified=None,
                 uncertainty_resolved=None,affected_parties_reviewed=None,stop_requested=False))
    assert advisory["phase"]=="HOLD" and advisory["execution_permitted"] is False
    # Advisory is retained for external-effect admission only. This owner-authorized
    # local research operation never requests an external action from AGAPE.
    outcomes={};forecasts={}
    for a in (A,B):
        hist=[]
        for v in history["rows"]:
            arms=v["agents"][a]
            scores={k:max(arms[k]["after"][z]/history["base"][a][z]-1 for z in (a,"anchor")) for k in arms}
            hist.append({"arms":{"A":{"risk":scores["OWN_MATCHED"]},"B":{"risk":scores["PROTECTED_TRANSFER"]},"C":{"risk":0.0}}})
        choice,risks=choose(hist)
        forecasts[a]=dict(choice={"A":"OWN","B":"PROTECTED","C":"FROZEN"}[choice],risks=risks,history=len(hist))
    r.dump(OUT/"precommit.json",dict(cycle=cycle_id,parents=old.G2,seed=SEED,max_queries=MAX_QUERIES,forecasts=forecasts,agape=advisory))
    for a in (A,B):
        threshold,cal=demand(models[a],datasets[a],56101)
        arms={}
        for mode in ("OWN","FIXED","DEMAND"):
            m,row=run_arm(models,datasets,a,threshold,mode)
            after=r.evaluate(m,datasets,anchor)
            row["after"]=after
            row["gate"]=n.promotion_gate(candidate_loss=after[a],incumbent_loss=base[a][a],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=base[a]["anchor"])
            if mode=="DEMAND":
                dest=OUT/f"{a}-g3-demand.pt"
                n.save_checkpoint(dest,m,{"agent_id":a,"generation":3,"parent_sha256":old.G2[a],"scope":"RESEARCH_ONLY","cycle":cycle_id})
                row["candidate_sha256"]=p.sha(dest.read_bytes())
                row["candidate_tensor_sha256"]=r.tensors(m)
            arms[mode]=row
        assert all([z["batch"] for z in v["trace"]]==[z["batch"] for z in arms["OWN"]["trace"]] for v in arms.values())
        outcomes[a]=dict(threshold=threshold,calibration=cal,arms=arms)
        print("CONDUCTOR_AGENT_EVENT="+json.dumps(dict(cycle=cycle_id,agent=a,metrics={k:{z:v[z] for z in ("after","queries","accepted","cpu_seconds","gate")} for k,v in arms.items()})),flush=True)
    report=dict(schema="janus.conductor.agent_causal_symbiosis.r54c.v1",cycle_id=cycle_id,cycle_receipt_sha256=canonical_sha(receipt),
                run=os.environ["GITHUB_RUN_ID"],source=os.environ["GITHUB_SHA"],parents=old.G2,base=base,results=outcomes,
                agape_advisory=advisory,tachyon_forecasts=forecasts,optimizer_updates=72,
                gs_delta=0,authority_delta=0,production_promotion=False,resident_admission=False,
                limitations=["one seed; same pilot documents","demand rule not native AKINATOR","peer registry mapping not native GRAF retrieval","CROFT not invoked","AGAPE native advisory only, no external authority","TACHYON forecast recorded, not controlling arms","optimizer reset","G3 research custody only"])
    r.dump(OUT/"report.json",report)
    files={f.name:dict(bytes=f.stat().st_size,sha256=p.sha(f.read_bytes())) for f in OUT.iterdir() if f.is_file()}
    r.dump(OUT/"manifest.json",dict(files=files,cycle_id=cycle_id,parents=old.G2,production_promotion=False))
def verify(root):
    manifest=json.loads((root/"manifest.json").read_bytes())
    assert manifest["production_promotion"] is False
    assert set(manifest["files"])=={"report.json","precommit.json",*(f"{a}-g3-demand.pt" for a in (A,B))}
    for name,row in manifest["files"].items():
        f=root/name
        assert f.is_file() and not f.is_symlink() and f.stat().st_size==row["bytes"] and p.sha(f.read_bytes())==row["sha256"]
    report=json.loads((root/"report.json").read_bytes())
    assert report["cycle_id"]==manifest["cycle_id"] and report["parents"]==old.G2 and report["production_promotion"] is False
    for a in (A,B):
        row=report["results"][a]["arms"]["DEMAND"]
        m,obj=r.load(root/f"{a}-g3-demand.pt",row["candidate_sha256"])
        assert obj["meta"]["parent_sha256"]==old.G2[a] and obj["meta"]["agent_id"]==a and r.tensors(m)==row["candidate_tensor_sha256"]
    print("CONDUCTOR_R54C_CUSTODY=2/2",flush=True)
if __name__=="__main__":
    if len(sys.argv)>1:verify(Path(sys.argv[1]))
    else:main()
