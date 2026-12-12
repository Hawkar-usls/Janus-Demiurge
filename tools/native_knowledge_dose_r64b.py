"""R6.4B: matched document exposure / replay dose in the native MAAT loop.
No learned ranking or production authority. Same document, 8 common sequences,
4 matched-length extra document or suffix sequences; same memory RNG.
"""
import random,time
import torch
from janus_model import train_registry as n
from janus_model.extensions import native_continuity as c,native_portable as p
from tools.native_hereditary_optimization_r58 import need
from tools.native_replay_homeostasis_r62 import HEADER,CLOSE
from tools.native_knowledge_acquisition_r64 import tensor

def build_bank(cohort,seed,steps,model,memstream,plan_sha):
    start=time.monotonic_ns()
    raw=cohort["train"].read_bytes();receipt=cohort["receipt"]
    need(p.verify(receipt) and p.digest(raw)==receipt["train_sha256"],"R64B_TRAIN_PIN")
    docs=[];end=0;known=set(receipt["train_documents"])
    for m in HEADER.finditer(raw):
        sha=m.group(1).decode()
        if sha not in known:continue
        stop=raw.find(CLOSE,m.end());need(stop>=0,"R64B_CLOSE")
        body=raw[m.end():stop];end=max(end,stop+len(CLOSE))
        if len(body)>=512:docs.append((sha,body))
    suffix=raw[end:]
    need(p.digest(suffix)==receipt["shared_suffix_sha256"],"R64B_SUFFIX_PIN")
    need(len(docs)>=steps and len(set(s for s,_ in docs))==len(docs),"R64B_POOL")
    random.Random(seed+6400).shuffle(docs)
    g=torch.Generator().manual_seed(seed+6401);ctx=model.config.context_length
    def batch(raw,count):return n.batch_from(tensor(raw),count,ctx,g)
    data=[];meta=[]
    for sha,body in docs[:steps]:
        x,y=batch(body,8);sx,sy=batch(suffix,4);dx,dy=batch(body,4)
        a=(torch.cat((x,sx)),torch.cat((y,sy)))
        b=(torch.cat((x,dx)),torch.cat((y,dy)))
        base={"index":0,"document_sha256":sha,"body_sha256":p.digest(body),"common_batch_sha256":c.batch_digest(x,y)}
        rows=[{**base,"document_sequences":8,"batch_sha256":c.batch_digest(*a)},{**base,"document_sequences":12,"batch_sha256":c.batch_digest(*b)}]
        data.append([(*a,rows[0]),(*b,rows[1])]);meta.append(rows)
    rec=p.seal({"schema":"janus.knowledge.dose.bank.r64b.v1","plan_sha256":plan_sha,"cohort_sha256":receipt["sha256"],"seed":seed,"candidates":meta,"ranking_backward_evaluations":0,"wall_ns":time.monotonic_ns()-start,"authority":False})
    return {"receipt":rec,"steps":data}

def select(bank,step,name):
    need(name in ("RANDOM_50","DOC_50","DOC_25","MEMORY_ONLY"),"R64B_ARM")
    x,y,row=bank["steps"][step-1][int(name in ("DOC_50","DOC_25"))]
    need(c.batch_digest(x,y)==row["batch_sha256"],"R64B_SELECTED_BYTES")
    return x,y,dict(row)

def summarize_selection(rows,plan):
    by={(r["cohort"],r["seed"],r["arm"]):r for r in rows};out=[]
    for r in rows:
        if r["arm"] not in ("DOC_50","DOC_25"):continue
        label="RANDOM_50" if r["arm"]=="DOC_50" else "DOC_50"
        base=by[r["cohort"],r["seed"],label]
        need(all(r[k]==base[k] for k in ("candidate_bank_sha256","memory_batch_sequence_sha256","selected_documents","baseline")),"R64B_MATCH")
        own="new_"+r["cohort"].lower()
        out.append({"cohort":r["cohort"],"seed":r["seed"],"arm":r["arm"],"control":label,"relative_own_gain":(base["losses"][own]-r["losses"][own])/r["baseline"][own],"protected_gate":bool(r["gate"]["promote"] and r["additional_improved"]),"receipt_sha256":r["sha256"],"control_receipt_sha256":base["sha256"]})
    return {"records":out,"scope":"DOC_50 isolates suffix replacement; DOC_25 versus DOC_50 isolates replay dose; same reserved validation is diagnostic only"}

if __name__=="__main__":
    from tools import native_causal_gradient_r60
    native_causal_gradient_r60.main(mixture=True,acquisition=True,knowledge=True,knowledge_dose=True)
