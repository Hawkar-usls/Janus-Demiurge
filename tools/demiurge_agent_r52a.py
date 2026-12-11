"""R5.2A: native checkpoint shadow specialization on actual repository material.
Existing Scout identities are attribution only; not proof of resident admission.
No target code is executed; no production weights or external provider calls.
"""
import copy, hashlib, json, os, subprocess, time
from pathlib import Path
import torch
from janus_model import train_registry as n, corpus
from janus_model.extensions.native_continuity import batch_digest

OUT=Path("runtime/r52a")
PARENT=Path("janus_model/checkpoints/promoted.pt")
AGENTS=("SCOUT_HRAIN_02","SCOUT_GENESIS_17")
def sha(raw):
    return hashlib.sha256(raw).hexdigest()
def git(*args):
    return subprocess.check_output(["git",*map(str,args)],timeout=120)
def build(agent):
    root=Path("inputs")/agent
    head=git("-C",root,"rev-parse","HEAD").decode().strip()
    paths=git("-C",root,"ls-tree","-r","--name-only","HEAD").decode().splitlines()
    data=[bytearray(),bytearray()]
    rows=[]; seen=set()
    for path in sorted(paths,key=lambda p:sha(p.encode())):
        p=Path(path)
        if p.suffix.lower() not in (".md",".markdown") or any(x.startswith(".") for x in p.parts) or corpus.SECRETISH.search(p.name):
            continue
        if p.parts[0] not in ("docs","protocol","README.md","README.ru.md","README","research") and len(p.parts)>1:
            continue
        info=git("-C",root,"ls-tree","-l","HEAD","--",path).decode().split()
        if len(info)<4 or info[0]!="100644" or not info[3].isdigit() or not 1024<=int(info[3])<=150000:
            continue
        raw=git("-C",root,"show","HEAD:"+path)
        clean=corpus.scrub(raw.decode("utf-8",errors="replace")).encode()
        h=sha(clean)
        if h in seen or not clean: continue
        i=int(int(h[:8],16)%5==0)
        cap=(240000,60000)[i]
        if len(data[i])>=cap: continue
        chunk=clean[:cap-len(data[i])]
        data[i].extend(chunk+b"\n")
        rows.append(dict(path=path,sha256=sha(raw),clean_sha256=h,split=("train","holdout")[i],used_bytes=len(chunk)))
        seen.add(h)
        if len(data[0])>=240000 and len(data[1])>=60000: break
    if min(len(data[0]),len(data[1]))<8192 or sum(r["split"]=="holdout" for r in rows)<2:
        raise RuntimeError("HOLD_INSUFFICIENT_REAL_REPOSITORY_CORPUS:"+agent)
    streams=[]
    for i,b in enumerate(data):
        p=OUT/f"{agent}-{i}.txt"
        p.write_bytes(b)
        streams.append(n.tokens(p))
        p.unlink()
    return streams,dict(agent_id=agent,head=head,records=rows,stream_sha256=[sha(b) for b in data],bytes=[len(b) for b in data])

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    parent_hash=sha(PARENT.read_bytes())
    parent,_=n.load_checkpoint(PARENT,expected_sha256=parent_hash)
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    datasets={a:build(a) for a in AGENTS}
    train_hashes={r["clean_sha256"] for _,m in datasets.values() for r in m["records"] if r["split"]=="train"}
    hold_hashes={r["clean_sha256"] for _,m in datasets.values() for r in m["records"] if r["split"]=="holdout"}
    if train_hashes & hold_hashes: raise RuntimeError("CROSS_REPO_EXACT_DUPLICATE")
    def evaluate(model):
        return {k:n.eval_loss(model,s,4,8,1729) for k,s in
                [(a,datasets[a][0][1]) for a in AGENTS]+[("anchor",anchor)]}
    base=evaluate(parent)
    results=[]
    for a in AGENTS:
        n.seed_everything(52001)
        model=copy.deepcopy(parent).train()
        g=torch.Generator().manual_seed(52002)
        opt=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
        batches=[]; losses=[]
        started=time.monotonic(); cpu=time.process_time()
        for i in range(24):
            x,y=n.batch_from(datasets[a][0][0],12,model.config.context_length,g)
            batches.append(batch_digest(x,y))
            logits,loss=model(x,y)
            losses.append(n.maat_guarded_step(model,opt,logits,loss,i+1))
        after=evaluate(model)
        delta={k:after[k]/base[k]-1 for k in base}
        total=sum(float((p.detach()-q.detach()).double().square().sum()) for p,q in zip(model.parameters(),parent.parameters()))
        norm=sum(float(q.detach().double().square().sum()) for q in parent.parameters())
        gate=n.promotion_gate(candidate_loss=after[a],incumbent_loss=base[a],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=base["anchor"])
        candidate=OUT/f"{a}.pt"
        n.save_checkpoint(candidate,model,{"scope":"SHADOW_ONLY","agent_id":a,"parent_sha256":parent_hash})
        row=dict(agent_id=a,repository_corpus=datasets[a][1],before=base,after=after,relative_delta=delta,
                 relative_parameter_l2=(total/norm)**.5,checkpoint_sha256=sha(candidate.read_bytes()),parent_sha256=parent_hash,
                 batch_sha256=batches,train_losses=losses,optimizer_updates=24,learning_rate=3e-5,
                 wall_seconds=time.monotonic()-started,cpu_seconds=time.process_time()-cpu,
                 local_gate=gate,decision="HOLD_INDEPENDENT_REVIEW",production_promotion=False)
        results.append(row)
        print("AGENT_WEIGHT_EVENT="+json.dumps({k:row[k] for k in ("agent_id","relative_delta","relative_parameter_l2","checkpoint_sha256","decision")},allow_nan=False),flush=True)
    report=dict(schema="janus.demiurge.r52a.shadow.v1",run=os.environ["GITHUB_RUN_ID"],source=os.environ["GITHUB_SHA"],
                parent_sha256=parent_hash,results=results,corpora={a:datasets[a][1] for a in AGENTS},
                authority_delta=0,gs_delta=0,production_promotion=False,resident_admission=False,
                limitations=["one seed per identity","exact document split only; pretraining overlap unknown","no independently verified code improvement","candidate weights not resident inheritance"])
    (OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
