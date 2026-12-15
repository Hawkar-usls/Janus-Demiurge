"""R4.4 semantic-state immunity: protected token-local features, uncertainty
branches, calibrated abstention and separate semantic vs numerical identity.
Synthetic tasks; frozen native checkpoint; no production writes."""
import argparse
import json
import math
from pathlib import Path
import torch
from torch import nn
from janus_model.model import ByteTokenizer
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint
from janus_model.cognitive_innervation_r2 import seal
from janus_model.cognitive_virtual_memory_r42 import make_pages,pair_pages,truth,prompt

@torch.no_grad()
def receptor(model,state,page):
    text=prompt(state,page)
    ids=ByteTokenizer.encode(text,bos=True)
    if len(ids)>model.config.context_length:raise ValueError("WINDOW")
    # Fixed protocol addresses, not decoded answer labels. Read hidden vectors
    # at the state and BIT token positions, plus the terminal representation.
    state_pos=1+len("S=".encode())
    bit_pos=1+len(text[:text.index(";BIT=")+5].encode())
    captured=[]
    hook=model.norm.register_forward_hook(lambda _m,_i,x:captured.append(x[0,[state_pos,bit_pos,len(ids)-1]].detach().clone()))
    try:model(torch.tensor([ids]))
    finally:hook.remove()
    if len(captured)!=1 or not torch.isfinite(captured[0]).all():raise ValueError("RECEPTOR_HOLD")
    return captured[0],len(ids)

def head_for(model):
    return nn.Sequential(nn.Linear(2*model.config.d_model,64),nn.Tanh(),nn.Linear(64,2))

def vector(x):return x[:2].flatten()

def fit(model,count=512):
    xs=[];ys=[];cost=0
    for i in range(count):
        p=make_pages(950000+i,2)[0]
        state=(i//2)%2;bit=i%2
        p["data"]=p["data"][:-1]+str(bit)
        x,n=receptor(model,state,p)
        xs.append(vector(x));ys.append(state^bit);cost+=n*n
    x=torch.stack(xs);y=torch.tensor(ys)
    torch.manual_seed(441)
    head=head_for(model)
    opt=torch.optim.AdamW(head.parameters(),lr=.003)
    gen=torch.Generator().manual_seed(442)
    for _ in range(100):
        for batch in torch.randperm(count,generator=gen).split(64):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(head(x[batch]),y[batch])
            loss.backward();opt.step()
    head.eval()
    return head,{"examples":count,"accuracy":float((head(x).argmax(-1)==y).float().mean()),"native_forward_calls":count,"attention_pairs_upper_bound":cost}

def stats(v):
    return [float(v.square().mean().sqrt()),float(v.abs().max())]

def bounds(rows):
    return [[min(x[i] for x in rows)*.9,max(x[i] for x in rows)*1.1] for i in range(2)]

def anomalous(v,limits):
    return any(not lo<=a<=hi for a,(lo,hi) in zip(stats(v),limits))

@torch.no_grad()
def calibration(model,head):
    rows=[];pred=[];cost=0
    for i in range(128):
        p=make_pages(960000+i,2)[0]
        s=i%2;x,n=receptor(model,s,p);v=vector(x);cost+=n*n
        prob=head(v).softmax(-1);confidence=float(prob.max())
        rows.append(stats(v));pred.append((confidence,int(prob.argmax())==(s^int(p["data"][-1]))))
    limits=bounds(rows)
    # Threshold selected on validation only, never on the final exam.
    choices=[]
    for t in (.5,.75,.9,.95,.99):
        accepted=[ok for conf,ok in pred if conf>=t]
        if accepted and sum(accepted)/len(accepted)>=.99:choices.append((len(accepted),t,sum(accepted)))
    best=max(choices,default=(0,1.1,0))
    return {"threshold":best[1],"accepted":best[0],"correct":best[2],"total":128,"limits":limits,
            "native_forward_calls":128,"attention_pairs_upper_bound":cost}

def semantic_trace(rows):
    # Raw activation statistics remain in the evidence journal, but do not
    # participate in cross-environment discrete semantic identity.
    return seal([{"page":r["page"],"input":r["input"],"output":r["output"],"decision":r["decision"]} for r in rows])

@torch.no_grad()
def walk(model,head,pages,cal,mode,fault=False):
    mass=torch.tensor([1.,0.]);state=0;rows=[];calls=0;cost=0;flags=0;uncertain=0
    for i,page in enumerate(pages):
        before=state
        if mode=="EXACT":
            state^=int(page["data"][-1]);decision="EXACT";risk=0.;branches=None;sensors=[]
        else:
            probs=[];sensors=[];bad=False
            states=(0,1) if mode=="BRANCH" else (state,)
            for s in states:
                hidden,n=receptor(model,s,page);calls+=1;cost+=n*n
                v=vector(hidden)
                if fault and i==len(pages)//2:v=torch.zeros_like(v)
                alarm=anomalous(v,cal["limits"]);flags+=int(alarm);bad|=alarm
                prob=head(v).softmax(-1)
                probs.append(prob)
                sensors.append({"rms_peak":stats(v),"anomaly":alarm,"state_hypothesis":s})
            if mode=="BRANCH":
                mass=mass @ torch.stack(probs)
                risk=1.-float(mass.max());state=int(mass.argmax())
                branches=[float(mass[0]),float(mass[1])]
            else:
                risk=1.-float(probs[0].max());state=int(probs[0].argmax());branches=None
            uncertain+=int(bad or 1.-risk<cal["threshold"])
            decision="HOLD" if bad or 1.-risk<cal["threshold"] else "PROVISIONAL"
        rows.append({"page":i,"input":before,"output":state,"decision":decision,"risk":risk,"branches":branches,"sensors":sensors,
                     "source_sha256":seal(page)})
    return {"answer":state,"accepted":mode=="EXACT" or uncertain==0,"rows":rows,"semantic_sha256":semantic_trace(rows),
            "native_forward_calls":calls,"attention_pairs_upper_bound":cost,"anomaly_flags":flags,"uncertain_steps":uncertain}

def evaluate(model,head,cal):
    scores={};journal=[];tip=None
    for length in (4,8,16,32):
        group={m:{"tasks":0,"correct":0,"accepted":0,"accepted_correct":0,"pairs_correct":0,"accepted_pairs_correct":0,
                  "native_forward_calls":0,"attention_pairs_upper_bound":0,"anomaly_flags":0} for m in ("GREEDY","BRANCH","EXACT")}
        for i in range(16):
            a,b=pair_pages(970000+length*1000+i,length)
            for mode,c in group.items():
                oks=[];accepted=[]
                for side,pages in enumerate((a,b)):
                    r=walk(model,head,pages,cal,mode)
                    ok=r["answer"]==truth(pages);oks.append(ok);accepted.append(r["accepted"])
                    c["tasks"]+=1;c["correct"]+=int(ok);c["accepted"]+=int(r["accepted"])
                    c["accepted_correct"]+=int(r["accepted"] and ok)
                    for key in ("native_forward_calls","attention_pairs_upper_bound","anomaly_flags"):c[key]+=r[key]
                    row={"length":length,"pair":i,"side":side,"mode":mode,"expected":truth(pages),"result":r,"parent":tip}
                    row["sha256"]=seal(row);tip=row["sha256"];journal.append(row)
                c["pairs_correct"]+=int(all(oks));c["accepted_pairs_correct"]+=int(all(oks) and all(accepted))
        scores[str(length)]=group
    fault_scores={"tasks":16,"detected":0,"held":0,"clean_false_alarm":0}
    for i in range(16):
        p=make_pages(990000+i,8)
        a=walk(model,head,p,cal,"BRANCH",fault=True)
        b=walk(model,head,p,cal,"BRANCH")
        fault_scores["detected"]+=int(a["anomaly_flags"]>0)
        fault_scores["held"]+=int(not a["accepted"])
        fault_scores["clean_false_alarm"]+=int(b["anomaly_flags"]>0)
    return scores,journal,fault_scores

def main(out):
    torch.set_num_threads(2);torch.manual_seed(443)
    ck=sha256_file(PROMOTED);model,_=load_checkpoint(PROMOTED,expected_sha256=ck);model.eval()
    for p in model.parameters():p.requires_grad_(False)
    head,training=fit(model);cal=calibration(model,head)
    scores,journal,faults=evaluate(model,head,cal)
    out.mkdir(parents=True,exist_ok=False)
    hp=out/"protected-head.pt";torch.save({"state_dict":head.state_dict(),"checkpoint":ck},hp)
    # Ascension requires all smaller lengths to pass too, not just lucky maxima.
    vcs=0
    for length in (4,8,16,32):
        c=scores[str(length)]["BRANCH"]
        if c["accepted_correct"]>=29 and c["accepted_pairs_correct"]>=13:vcs=length
        else:break
    if sha256_file(PROMOTED)!=ck:raise ValueError("CHECKPOINT_DRIFT")
    receipt={"schema":"janus.semantic_state_immunity.r44","status":"CONTROLLED_IMMUNITY_EXAM","checkpoint":ck,
             "head_sha256":sha256_file(hp),"training":training,"calibration":cal,"scores":scores,"fault_injection":faults,
             "candidate_vcs_verified_pages":vcs,"physical_context":model.config.context_length,"journal_tip":journal[-1]["sha256"],
             "synthetic_tasks":True,"fault_model":"ZEROED_LOCAL_HIDDEN_VECTOR_ONLY","cross_runner_retest":False,
             "native_weights_updated":False,"production_admitted":False,"external_model_calls":0,"paid_provider_calls":0}
    receipt["sha256"]=seal(receipt)
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True))
    (out/"journal.json").write_text(json.dumps(journal,indent=2,sort_keys=True))
    print(json.dumps(receipt,sort_keys=True))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
