"""R4.2: bounded virtual working state with real native activations.

The trained candidate is an isolated state-transition head, not a promoted
Transformer. Synthetic counterfactual tasks separate access from reasoning.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile
import time

import torch
from torch import nn
from janus_model.model import ByteTokenizer
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint
from janus_model.cognitive_innervation_r2 import seal
from janus_model.cognitive_nervous_system_r4 import features

def make_pages(seed,length):
    if not 2<=length<=32:raise ValueError("PAGE_LIMIT")
    rng=random.Random(seed)
    pages=[]
    for i in range(length):
        noise="".join(rng.choice("abcdef ghijklmnop") for _ in range(76))
        pages.append({"address":f"{'LEFT_HRAIN' if i%2==0 else 'RIGHT_INAIHR'}:{i}",
                      "next":i+1 if i+1<length else None,
                      "data":noise+";BIT="+str(rng.randrange(2))})
    return pages

def pair_pages(seed,length):
    a=make_pages(seed,length)
    b=[dict(p) for p in a]
    i=random.Random(seed+123).randrange(length-1)
    b[i]["data"]=a[i]["data"][:-1]+str(1-int(a[i]["data"][-1]))
    assert a[-1]==b[-1]
    return a,b

def truth(pages):
    return sum(int(p["data"][-1]) for p in pages)%2

def prompt(state,page):
    return f"S={state};{page['data']};XOR="

def head_for(model):
    return nn.Sequential(nn.Linear(model.config.d_model,64),nn.Tanh(),nn.Linear(64,2))

def train(model,count=768):
    x=[];y=[];cost=0
    for i in range(count):
        p=make_pages(910000+i,2)[0]
        s=(i//2)%2
        # Four equally represented transition classes.
        bit=i%2;p["data"]=p["data"][:-1]+str(bit)
        v,_,n=features(model,prompt(s,p))
        x.append(v);y.append(s^bit);cost+=n*n
    x=torch.stack(x);y=torch.tensor(y)
    torch.manual_seed(11273)
    h=head_for(model)
    opt=torch.optim.AdamW(h.parameters(),lr=.003)
    g=torch.Generator().manual_seed(835)
    for _ in range(180):
        for batch in torch.randperm(count,generator=g).split(64):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(h(x[batch]),y[batch])
            loss.backward();opt.step()
    return h.eval(),{"examples":count,"accuracy":float((h(x).argmax(-1)==y).float().mean()),
                     "native_forward_calls":count,"attention_pairs_upper_bound":cost}

def write_state(path,state):
    # Local experiment checkpoint, atomic replacement; no persistent NIMB claim.
    obj={**state,"sha256":seal(state)}
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,sort_keys=True))
    tmp.replace(path)

def read_state(path,task,checkpoint,head_hash,pages,previous_digest):
    obj=json.loads(path.read_text())
    claimed=obj.pop("sha256",None)
    if claimed!=seal(obj) or obj["task"]!=task or obj["checkpoint"]!=checkpoint or obj["head_hash"]!=head_hash or obj["page_set_sha256"]!=seal(pages) or obj["previous_step_sha256"]!=previous_digest:
        raise ValueError("STATE_BINDING_HOLD")
    if type(obj["next"]) is not int or not 0<=obj["next"]<=len(pages) or type(obj["state"]) is not int or obj["state"] not in (0,1):
        raise ValueError("INVALID_WORKING_STATE")
    return obj

@torch.no_grad()
def walk(model,h,pages,mode,checkpoint,head_hash,task,resume_path=None):
    state=0;steps=[];cost=0;calls=0;parent=None;resumed=False
    visited=set()
    for i,p in enumerate(pages):
        if p["address"] in visited or p["next"]!=(i+1 if i+1<len(pages) else None):
            raise ValueError("ROUTE_BINDING_HOLD")
        visited.add(p["address"])
        input_state=state
        if mode=="EXACT":
            # Explicit algorithmic control, not neural reasoning.
            state^=int(p["data"][-1])
            sensor=None
        elif mode in ("LEARNED_STATE","NO_STATE","BASE_NATIVE"):
            if mode=="NO_STATE":input_state=0
            v,logits,n=features(model,prompt(input_state,p))
            if n>model.config.context_length:raise ValueError("WINDOW")
            out=logits[[48,49]] if mode=="BASE_NATIVE" else h(v)
            state=int(out.argmax())
            calls+=1;cost+=n*n
            sensor={"rms":float(v.square().mean().sqrt()),"peak":float(v.abs().max()),"input_tokens":n}
        else:raise ValueError("MODE")
        row={"page":i,"address":p["address"],"page_sha256":seal(p),"input_state":input_state,
             "output_state":state,"sensor":sensor,"parent_sha256":parent}
        row["sha256"]=seal(row);parent=row["sha256"];steps.append(row)
        if resume_path is not None and i+1==len(pages)//2:
            working={"task":task,"checkpoint":checkpoint,"head_hash":head_hash,"page_set_sha256":seal(pages),
                     "next":i+1,"state":state,"previous_step_sha256":parent}
            write_state(resume_path,working)
            # Discard state and reconstruct it from the serialized checkpoint.
            state=None
            restored=read_state(resume_path,task,checkpoint,head_hash,pages,parent)
            if restored["next"]!=i+1:raise ValueError("RESUME_POSITION")
            state=restored["state"];resumed=True
    return {"answer":state,"steps":steps,"forward_calls":calls,"attention_pairs_upper_bound":cost,"resumed":resumed}

def evaluate(model,h,checkpoint,head_hash,out,pairs=16):
    modes=("LEARNED_STATE","NO_STATE","BASE_NATIVE","EXACT")
    scores={};journal=[];parent=None
    for length in (4,8,16):
        group={m:{"tasks":0,"correct":0,"counterfactual_pairs_correct":0,"native_forward_calls":0,
                 "attention_pairs_upper_bound":0,"resume_matches":0,"verified_source_bytes_processed":0,
                 "max_page_tokens":0} for m in modes}
        for i in range(pairs):
            a,b=pair_pages(920000+length*1000+i,length)
            assert truth(a)!=truth(b)
            assert sum(len(p["data"].encode()) for p in a)>model.config.context_length
            for mode in modes:
                correct=[]
                for side,pages in enumerate((a,b)):
                    key=f"{length}:{i}:{side}:{mode}"
                    r=walk(model,h,pages,mode,checkpoint,head_hash,key)
                    c=group[mode];ok=r["answer"]==truth(pages);correct.append(ok)
                    c["tasks"]+=1;c["correct"]+=int(ok)
                    c["native_forward_calls"]+=r["forward_calls"]
                    c["attention_pairs_upper_bound"]+=r["attention_pairs_upper_bound"]
                    c["verified_source_bytes_processed"]+=sum(len(p["data"].encode()) for p in pages)
                    c["max_page_tokens"]=max(c["max_page_tokens"],max((s["sensor"]["input_tokens"] for s in r["steps"] if s["sensor"]),default=0))
                    if mode=="LEARNED_STATE" and i==0:
                        resumed=walk(model,h,pages,mode,checkpoint,head_hash,key,out/"working-state.json")
                        c["resume_matches"]+=int(resumed["resumed"] and resumed["answer"]==r["answer"] and resumed["steps"]==r["steps"])
                        c.setdefault("extra_resume_forward_calls",0);c["extra_resume_forward_calls"]+=resumed["forward_calls"]
                    row={"task":key,"expected":truth(pages),"result":r,"parent_sha256":parent}
                    row["sha256"]=seal(row);parent=row["sha256"];journal.append(row)
                c["counterfactual_pairs_correct"]+=int(all(correct))
        scores[str(length)]=group
    return scores,journal

def main(out):
    torch.set_num_threads(2);torch.manual_seed(902)
    start=time.monotonic()
    checkpoint=sha256_file(PROMOTED)
    model,_=load_checkpoint(PROMOTED,expected_sha256=checkpoint);model.eval()
    for p in model.parameters():p.requires_grad_(False)
    h,training=train(model)
    out.mkdir(parents=True,exist_ok=False)
    head=out/"state-head.pt";torch.save({"state_dict":h.state_dict(),"checkpoint_sha256":checkpoint},head)
    head_hash=sha256_file(head)
    scores,journal=evaluate(model,h,checkpoint,head_hash,out)
    if sha256_file(PROMOTED)!=checkpoint:raise ValueError("CHECKPOINT_DRIFT")
    # VCS is only a measured task-specific candidate; threshold is intentionally
    # strict and not a production-admission permission.
    eligible=[int(k) for k,g in scores.items() if g["LEARNED_STATE"]["correct"]>=29 and g["LEARNED_STATE"]["counterfactual_pairs_correct"]>=13 and g["LEARNED_STATE"]["resume_matches"]==2]
    result={"schema":"janus.cognitive_virtual_memory.r4.2","status":"CONTROLLED_WORKING_STATE_EXAM",
            "checkpoint_sha256":checkpoint,"candidate_head_sha256":head_hash,
            "physical_context":model.config.context_length,"training":training,"scores":scores,
            "candidate_vcs_verified_pages":max(eligible,default=0),"vcs_threshold":"29/32 answers, 13/16 counterfactual pairs, 2/2 resume checks",
            "synthetic_pages":True,"actual_native_activations":True,"external_route_dispatch":True,
            "real_bicameral_integration":False,"durable_nimb":False,"production_admitted":False,
            "native_weights_updated":False,"external_model_calls":0,"paid_provider_calls":0,
            "elapsed_seconds":time.monotonic()-start,"journal_tip":journal[-1]["sha256"]}
    result["sha256"]=seal(result)
    (out/"receipt.json").write_text(json.dumps(result,indent=2,sort_keys=True))
    (out/"journal.json").write_text(json.dumps(journal,indent=2,sort_keys=True))
    print(json.dumps(result,sort_keys=True))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
