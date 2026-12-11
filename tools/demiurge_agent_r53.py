"""R5.3 research-only NIMB custody, cross-run weight restore and specialist comparison."""
import copy, hashlib, json, os, statistics, sys, time
from pathlib import Path
import torch
from janus_model import train_registry as n
from janus_model.extensions.native_continuity import batch_digest
from tools import demiurge_agent_r52a as p

OUT=Path("runtime/r53")
INPUT=Path("runtime/r53-input")
A,B=p.AGENTS
PARENT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
EXPECTED={A:"ac7d4b7815b7e610da535122d03b6c548be6258796df6c7bedc1dd965b43bc71",B:"54732b368413ec856a97d33393709dffaa65acdd3a9b1a56cfb8a79ec672dadc"}
RECEIPT="7622a09d27f57e40a707de317b71181026b13680e919a272a3df671dfac45c1b"

def hashfile(path):
    return p.sha(path.read_bytes())
def dump(path,value):
    path.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n")
def tensors(model):
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        x=t.detach().cpu().contiguous()
        h.update(json.dumps([name,list(x.shape),str(x.dtype)],separators=(",",":")).encode())
        h.update(bytes(x.view(torch.uint8).flatten().tolist()))
    return h.hexdigest()
def load(path,expected):
    m,obj=n.load_checkpoint(path,expected_sha256=expected)
    return m.eval(),obj
def evaluate(model,datasets,anchor):
    return {k:statistics.mean(n.eval_loss(model,s,8,8,seed) for seed in (5301,5303,5307))
            for k,s in [(a,datasets[a][0][1]) for a in (A,B)]+[("anchor",anchor)]}
def train(model,datasets,sources,seed,check=None):
    n.seed_everything(seed)
    model=copy.deepcopy(model).train()
    g={a:torch.Generator().manual_seed(seed+1) for a in (A,B)}
    opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
    trace=[]
    for i,a in enumerate(sources):
        x,y=n.batch_from(datasets[a][0][0],12,model.config.context_length,g[a])
        h=batch_digest(x,y)
        if check is not None: assert h==check[a][i//2]
        logits,loss=model(x,y)
        v=n.maat_guarded_step(model,opt,logits,loss,i+1)
        trace.append(dict(source=a,batch_sha256=h,loss=v))
    return model.eval(),trace
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    p.OUT=OUT
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    prior_path=INPUT/"report.json"
    assert hashfile(prior_path)==RECEIPT
    prior=json.loads(prior_path.read_bytes())
    assert prior["run"]=="48880678250" and prior["parent_sha256"]==PARENT
    rows={r["agent_id"]:r for r in prior["results"]}
    parent,_=load(p.PARENT,PARENT)
    datasets={a:p.build(a) for a in (A,B)}
    for a in (A,B):
        assert datasets[a][1]["head"]==prior["corpora"][a]["head"]
        assert datasets[a][1]["stream_sha256"]==prior["corpora"][a]["stream_sha256"]
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    models={}; lineage={}
    for a in (A,B):
        source=INPUT/f"{a}.pt"
        m,obj=load(source,EXPECTED[a])
        assert obj["meta"]["agent_id"]==a and obj["meta"]["parent_sha256"]==PARENT
        assert rows[a]["checkpoint_sha256"]==EXPECTED[a]
        replay={k:n.eval_loss(m,s,4,8,1729) for k,s in [(z,datasets[z][0][1]) for z in (A,B)]+[("anchor",anchor)]}
        assert all(abs(replay[k]-rows[a]["after"][k])<1e-6 for k in replay)
        (OUT/f"{a}-g1.pt").write_bytes(source.read_bytes())
        models[a]=m
        lineage[a]=dict(g1_sha256=EXPECTED[a],g1_tensor_sha256=tensors(m),pilot_replayed=replay)
        print("AGENT_RESTORED="+json.dumps({"agent_id":a,"sha256":EXPECTED[a],"pilot_loss_reproduced":True}),flush=True)
    # One model with the same total training updates and exact same batches.
    general,trace=train(parent,datasets,[A,B]*24,52001,{a:rows[a]["batch_sha256"] for a in (A,B)})
    base=evaluate(parent,datasets,anchor)
    scores={a:evaluate(models[a],datasets,anchor) for a in (A,B)}
    mixed=evaluate(general,datasets,anchor)
    routed={a:scores[a][a] for a in (A,B)}
    # Equal-weight probability ensemble uses TWO forwards per batch; report separately.
    ensemble={}
    with torch.no_grad():
        for k,s in [(a,datasets[a][0][1]) for a in (A,B)]+[("anchor",anchor)]:
            vals=[]
            for seed in (5301,5303,5307):
                g=torch.Generator().manual_seed(seed)
                for _ in range(8):
                    x,y=n.batch_from(s,8,parent.config.context_length,g)
                    logits=[torch.log_softmax(models[a](x)[0],dim=-1) for a in (A,B)]
                    lp=torch.logaddexp(*logits)-__import__("math").log(2)
                    vals.append(float(-lp.gather(-1,y.unsqueeze(-1)).mean()))
            ensemble[k]=statistics.mean(vals)
    # G2 continuation from the actual individual weights, reset optimizer explicitly.
    for a in (A,B):
        child,updates=train(models[a],datasets,[a]*12,53001)
        after=evaluate(child,datasets,anchor)
        before=scores[a]
        gate=n.promotion_gate(candidate_loss=after[a],incumbent_loss=before[a],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=before["anchor"])
        dst=OUT/f"{a}-g2.pt"
        n.save_checkpoint(dst,child,{"scope":"RESEARCH_ONLY","agent_id":a,"generation":2,"parent_sha256":EXPECTED[a]})
        lineage[a].update(g2_sha256=hashfile(dst),g2_tensor_sha256=tensors(child),g2_parent_sha256=EXPECTED[a],
                          before=before,after=after,updates=updates,local_gate=gate,optimizer_resumed=False,decision="HOLD")
        print("AGENT_GENERATION="+json.dumps({"agent_id":a,"generation":2,"before":before,"after":after,"local_gate":gate["promote"]}),flush=True)
    summary=dict(base=base,specialists=scores,generalist=mixed,routed=routed,ensemble=ensemble,
                 routed_margin={a:mixed[a]-routed[a] for a in (A,B)},ensemble_margin={a:mixed[a]-ensemble[a] for a in (A,B)},
                 generalist_updates=48,population_g1_updates=48,routed_forwards=1,ensemble_forwards=2,generalist_forwards=1)
    report=dict(schema="janus.nimb.agent_biodiversity.r53.v1",run=os.environ["GITHUB_RUN_ID"],source=os.environ["GITHUB_SHA"],
                pilot_run=48880678250,pilot_artifact=16571982096,replication_run=48881132088,parent_sha256=PARENT,
                summary=summary,lineage=lineage,generalist_trace=trace,production_promotion=False,resident_admission=False,
                gs_delta=0,authority_delta=0,limitations=["same pilot documents, new evaluation samples only","oracle routing by repository label","ensemble double inference cost","one parent and one G1 pair","G2 optimizer reset","no independent EGO attestation"])
    dump(OUT/"report.json",report)
    files={f.name:{"sha256":hashfile(f),"bytes":f.stat().st_size} for f in OUT.iterdir() if f.is_file()}
    dump(OUT/"manifest.json",dict(schema="janus.nimb.agent_custody.r53.v1",files=files,run=report["run"],status="RESEARCH_CUSTODY_ONLY",production_promotion=False))
    print("R53_COMPARISON="+json.dumps(summary),flush=True)

def verify(root):
    manifest=json.loads((root/"manifest.json").read_bytes())
    assert manifest["schema"]=="janus.nimb.agent_custody.r53.v1" and manifest["production_promotion"] is False
    expected={"report.json",*(f"{a}-g{g}.pt" for a in (A,B) for g in (1,2))}
    assert set(manifest["files"])==expected
    assert {f.name for f in root.iterdir()}==expected|{"manifest.json"}
    for name,row in manifest["files"].items():
        f=root/name
        assert f.is_file() and not f.is_symlink() and f.stat().st_size==row["bytes"] and hashfile(f)==row["sha256"]
    r=json.loads((root/"report.json").read_bytes())
    assert r["run"]==manifest["run"] and r["production_promotion"] is False
    for a in (A,B):
        row=r["lineage"][a]
        assert row["g1_sha256"]==row["g2_parent_sha256"]==EXPECTED[a]
        for g in (1,2):
            m,obj=load(root/f"{a}-g{g}.pt",row[f"g{g}_sha256"])
            assert tensors(m)==row[f"g{g}_tensor_sha256"] and obj["meta"]["agent_id"]==a
            assert obj["meta"]["parent_sha256"]==(PARENT if g==1 else EXPECTED[a])
    print("NIMB_R53_RESTORE=4/4",flush=True)
if __name__=="__main__":
    if len(sys.argv)>1: verify(Path(sys.argv[1]))
    else: main()
