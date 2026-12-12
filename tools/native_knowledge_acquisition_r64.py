"""R6.4A: pre-update document selection on real train-only bytes.
Frozen-parent gradient alignment is a heuristic, not a learned value model.
Equal training tokens, shared candidate pools and historical memory batches.
No evaluation bytes in ranking.
"""
import math,time,random
import torch
from janus_model import train_registry as n
from janus_model.extensions import native_continuity as c,native_portable as p
from tools.native_hereditary_optimization_r58 import need
from tools.native_replay_homeostasis_r62 import HEADER,CLOSE

def tensor(raw):
    return torch.tensor(n.ByteTokenizer.encode(raw.decode("utf-8"),bos=True,eos=True),dtype=torch.long)

def cosine(a,b):
    ab=sum(float((x.double()*y.double()).sum()) for x,y in zip(a,b))
    aa=sum(float(x.double().square().sum()) for x in a)
    bb=sum(float(y.double().square().sum()) for y in b)
    need(aa>0 and bb>0 and all(math.isfinite(v) for v in (aa,bb,ab)),"R64_GRADIENT_GEOMETRY")
    return ab/(math.sqrt(aa*bb)+1e-20)

def build_bank(cohort,seed,steps,model,memstream,plan_sha):
    start=time.monotonic_ns()
    raw=cohort["train"].read_bytes();receipt=cohort["receipt"]
    need(p.verify(receipt) and p.digest(raw)==receipt["train_sha256"],"R64_TRAIN_PIN")
    heads=list(HEADER.finditer(raw));docs=[];known=set(receipt["train_documents"])
    end=0
    for m in heads:
        sha=m.group(1).decode()
        if sha not in known:continue
        stop=raw.find(CLOSE,m.end())
        need(stop>=0,"R64_RECORD_CLOSE")
        stop+=len(CLOSE);end=max(end,stop)
        body=raw[m.end():stop-len(CLOSE)]
        if len(body)>=512:docs.append((sha,body))
    suffix=raw[end:]
    need(p.digest(suffix)==receipt["shared_suffix_sha256"],"R64_SUFFIX_PIN")
    need(len({x[0] for x in docs})==len(docs) and len(docs)>=40,"R64_DOCUMENTS")
    rng=random.Random(seed+6400);rng.shuffle(docs)
    probe=docs[:8];pool=docs[8:];need(len(pool)>=4*steps,"R64_POOL")
    ctx=model.config.context_length;model.eval()
    gg=torch.Generator().manual_seed(seed+6401)
    params=tuple(model.parameters())
    def grad(x,y):
        logits,loss=model(x,y)
        need(bool(torch.isfinite(logits).all()) and bool(torch.isfinite(loss)),"R64_SCORE_LOSS")
        g=tuple(q.detach() for q in torch.autograd.grad(loss,params))
        need(all(bool(torch.isfinite(q).all()) for q in g),"R64_SCORE_GRAD")
        return float(loss.detach()),g
    def batch(raw,count):
        return n.batch_from(tensor(raw),count,ctx,gg)
    probe_batches=[batch(body,1) for _,body in probe]
    px=torch.cat([x for x,_ in probe_batches]);py=torch.cat([y for _,y in probe_batches])
    _,pg=grad(px,py)
    mx,my=n.batch_from(memstream,8,ctx,gg);_,mg=grad(mx,my)
    steps_data=[];metadata=[]
    for i in range(steps):
        sx,sy=batch(suffix,4);current=[];info=[]
        for j,(sha,body) in enumerate(pool[i*4:(i+1)*4]):
            x,y=batch(body,8);x=torch.cat((x,sx));y=torch.cat((y,sy))
            loss,g=grad(x,y);cp=cosine(g,pg);cm=cosine(g,mg)
            row={"index":j,"document_sha256":sha,"body_sha256":p.digest(body),"batch_sha256":c.batch_digest(x,y),"loss":loss,"probe_cosine":cp,"memory_cosine":cm,"value_score":cp+.5*cm}
            info.append(row);current.append((x,y,row))
        steps_data.append(current);metadata.append(info)
    rec=p.seal({"schema":"janus.knowledge.selection.bank.r64.v1","plan_sha256":plan_sha,"cohort_sha256":receipt["sha256"],"seed":seed,"probe_documents":[sha for sha,_ in probe],"probe_batch_sha256":c.batch_digest(px,py),"memory_reference_batch_sha256":c.batch_digest(mx,my),"candidates":metadata,"ranking_backward_evaluations":2+4*steps,"wall_ns":time.monotonic_ns()-start,"authority":False})
    print("R64_BANK="+p.canonical({"sha256":rec["sha256"],"seed":seed,"cohort":receipt["cohort"],"ranking_backward_evaluations":rec["ranking_backward_evaluations"]}).decode(),flush=True)
    return {"receipt":rec,"steps":steps_data}

def select(bank,step,name):
    candidates=bank["steps"][step-1]
    if name in ("RANDOM_50","MEMORY_ONLY"):idx=0
    elif name=="SURPRISE_50":idx=max(range(4),key=lambda j:candidates[j][2]["loss"])
    elif name=="VALUE_50":idx=max(range(4),key=lambda j:candidates[j][2]["value_score"])
    else:raise ValueError("R64_UNKNOWN_ARM")
    x,y,row=candidates[idx]
    need(c.batch_digest(x,y)==row["batch_sha256"],"R64_SELECTED_BYTES")
    return x,y,dict(row)

def summarize_acquisition(rows,plan):
    from tools.native_replay_acquisition_r62b import summarize_acquisition as base
    adapted=[]
    for row in rows:
        match=p.digest(p.canonical([row["candidate_bank_sha256"],row["memory_batch_sequence_sha256"]]))
        adapted.append({**row,"paired_batch_sha256":match})
    return base(adapted,plan)

def summarize_selection(rows,plan):
    by={(r["cohort"],r["seed"],r["arm"]):r for r in rows};out=[]
    for r in rows:
        if r["arm"] not in ("VALUE_50","SURPRISE_50"):continue
        control=by[r["cohort"],r["seed"],"RANDOM_50"]
        need(r["candidate_bank_sha256"]==control["candidate_bank_sha256"] and r["memory_batch_sequence_sha256"]==control["memory_batch_sequence_sha256"],"R64_MATCH")
        own="new_"+r["cohort"].lower()
        gain=(control["losses"][own]-r["losses"][own])/r["baseline"][own]
        out.append({"cohort":r["cohort"],"seed":r["seed"],"arm":r["arm"],"receipt_sha256":r["sha256"],"random_receipt_sha256":control["sha256"],"relative_own_gain_over_random":gain,"changed_documents":sum(a!=b for a,b in zip(r["selected_documents"],control["selected_documents"])),"protected_gate":bool(r["gate"]["promote"] and r["additional_improved"])})
    return {"records":out,"scope":"matched document selection; causal endpoint is actual reserved validation difference, not alignment score; no learned policy"}

if __name__=="__main__":
    from tools import native_causal_gradient_r60
    native_causal_gradient_r60.main(mixture=True,acquisition=True,knowledge=True)
