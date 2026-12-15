"""R4.5: bounded retry and protected neural state, cross-job semantic replay.

The task protocol exposes state and BIT token addresses. Both learned paths
share the same input/checkpoint; agreement is not independent evidence.
"""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from janus_model.model import ByteTokenizer
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint
from janus_model.cognitive_innervation_r2 import seal
from janus_model.cognitive_virtual_memory_r42 import make_pages,pair_pages,truth,prompt
from janus_model.cognitive_state_continuity_r43 import envelope,unpack

def native():
    torch.set_num_threads(2)
    ck=sha256_file(PROMOTED);m,_=load_checkpoint(PROMOTED,expected_sha256=ck)
    m.eval()
    for p in m.parameters():p.requires_grad_(False)
    return m,ck

def heads(m):
    return nn.ModuleDict({k:nn.Sequential(nn.Linear(2*m.config.d_model,32),nn.Tanh(),nn.Linear(32,2)) for k in ("context","protected")})

@torch.no_grad()
def sample(m,state,page):
    text=prompt(state,page)
    ids=ByteTokenizer.encode(text,bos=True)
    if len(ids)>m.config.context_length:raise ValueError("WINDOW")
    pos=[1+len("S="),1+len(text[:text.index(";BIT=")+5].encode())]
    data={}
    hooks=[]
    for name,layer in (("protected",m.token),("context",m.norm)):
        def receive(_m,_i,x,name=name):
            data[name]=x[0,pos].detach().clone().flatten()
        hooks.append(layer.register_forward_hook(receive))
    try:m(torch.tensor([ids]))
    finally:
        for h in hooks:h.remove()
    if set(data)!={"context","protected"} or any(not torch.isfinite(v).all() for v in data.values()):raise ValueError("SENSOR")
    return data,len(ids)

def stats(v):return [float(v.square().mean().sqrt()),float(v.abs().max())]

def fit(m):
    x={k:[] for k in ("context","protected")};y=[];cost=0
    for i in range(512):
        p=make_pages(1010000+i,2)[0];s=(i//2)%2;bit=i%2;p["data"]=p["data"][:-1]+str(bit)
        data,n=sample(m,s,p);cost+=n*n
        for k in x:x[k].append(data[k])
        y.append(s^bit)
    x={k:torch.stack(v) for k,v in x.items()};y=torch.tensor(y)
    torch.manual_seed(511);h=heads(m);opt=torch.optim.AdamW(h.parameters(),lr=.004)
    g=torch.Generator().manual_seed(512)
    for _ in range(100):
        for b in torch.randperm(len(y),generator=g).split(64):
            opt.zero_grad(set_to_none=True)
            loss=sum(nn.functional.cross_entropy(h[k](x[k][b]),y[b]) for k in x)
            loss.backward();opt.step()
    return h.eval(),{"examples":len(y),"native_forward_calls":len(y),"attention_pairs_upper_bound":cost,
        "accuracy":{k:float((h[k](x[k]).argmax(-1)==y).float().mean()) for k in x}}

@torch.no_grad()
def calibrate(m,h):
    rows={k:[] for k in h}
    for i in range(128):
        p=make_pages(1020000+i,2)[0];s=(i//2)%2;bit=i%2;p["data"]=p["data"][:-1]+str(bit)
        data,_=sample(m,s,p)
        for k,v in data.items():
            p0=h[k](v).softmax(-1)
            rows[k].append((stats(v),float(p0.max()),int(p0.argmax())==(s^bit)))
    cal={}
    for k,r in rows.items():
        valid=[]
        for t in (.5,.75,.9,.95,.99):
            ok=[z[2] for z in r if z[1]>=t]
            if len(ok)>=116 and all(ok):valid.append((len(ok),t))
        coverage,threshold=max(valid,default=(0,1.1))
        limits=[[min(z[0][i] for z in r)*.85,max(z[0][i] for z in r)*1.15] for i in range(2)]
        cal[k]={"threshold":threshold,"coverage":coverage,"total":len(r),"limits":limits}
    return cal

@torch.no_grad()
def inspect(m,h,cal,state,page,fault="NONE"):
    data,n=sample(m,state,page);r={}
    for k,v in data.items():
        if fault in ("BOTH_ZERO",k.upper()+"_ZERO"):v=torch.zeros_like(v)
        z=stats(v);alarm=any(not lo<=a<=hi for a,(lo,hi) in zip(z,cal[k]["limits"]))
        p=h[k](v).softmax(-1);choice=int(p.argmax());confidence=float(p.max())
        r[k]={"choice":choice,"confidence":confidence,"rms_peak":z,"alarm":alarm,
              "valid":not alarm and confidence>=cal[k]["threshold"]}
    return r,n

def decide(first,retry=None):
    a,b=first["context"],first["protected"]
    if a["valid"] and b["valid"] and a["choice"]==b["choice"]:return a["choice"],"AGREE"
    if retry is None:return None,"RETRY"
    x,y=retry["context"],retry["protected"]
    if x["valid"] and y["valid"] and x["choice"]==y["choice"]:return x["choice"],"RECOVERED_AGREE"
    if b["valid"] and y["valid"] and b["choice"]==y["choice"]:return y["choice"],"RECOVERED_PROTECTED"
    return None,"HOLD"

def walk(m,h,cal,pages,start=0,end=None,state=0,parent=None,fault="NONE"):
    end=len(pages) if end is None else end
    rows=[];calls=cost=0
    for i in range(start,end):
        p=pages[i];before=state
        active=fault if i==len(pages)//2 else "NONE"
        first_fault="CONTEXT_ZERO" if active=="TRANSIENT_CONTEXT" else active
        a,n=inspect(m,h,cal,state,p,first_fault);calls+=1;cost+=n*n
        choice,decision=decide(a);b=None
        if decision=="RETRY":
            b,n=inspect(m,h,cal,state,p,"NONE" if active=="TRANSIENT_CONTEXT" else active);calls+=1;cost+=n*n
            choice,decision=decide(a,b)
        row=envelope({"page":i,"address":p["address"],"source":seal(p),"before":before,"after":choice,"decision":decision,
                      "initial":a,"retry":b,"parent":parent})
        rows.append(row);parent=row["sha256"]
        if choice is None:break
        state=choice
    return {"state":state,"next":start+len(rows) if rows and rows[-1]["after"] is not None else start+len(rows)-1,
            "held":bool(rows and rows[-1]["after"] is None),"rows":rows,"tip":parent,"calls":calls,"cost":cost}

def semantic(rows):
    return [(r["page"],r["source"],r["before"],r["after"],r["decision"]) for r in rows]

def tasks():
    for length in (4,8,16,32):
        for i in range(8):
            for side,p in enumerate(pair_pages(1030000+length*1000+i,length)):
                yield f"{length}:{i}:{side}",p

def save(path,obj):
    with path.open("x",encoding="utf-8") as f:json.dump(obj,f,sort_keys=True)

def produce(out):
    m,ck=native();h,tr=fit(m);cal=calibrate(m,h)
    out.mkdir(parents=True,exist_ok=False)
    torch.save({"state_dict":h.state_dict(),"checkpoint":ck},out/"heads.pt")
    hh=sha256_file(out/"heads.pt")
    rows=[]
    for key,p in tasks():
        r=walk(m,h,cal,p,end=len(p)//2)
        rows.append(envelope({"task":key,"pages_sha256":seal(p),"checkpoint":ck,"head":hh,"prefix":r}))
    save(out/"prefix.json",rows)
    save(out/"manifest.json",envelope({"checkpoint":ck,"head":hh,"prefix_sha":sha256_file(out/"prefix.json"),"calibration":cal,"training":tr}))
    print("HANDOFF_MANIFEST_SHA256="+sha256_file(out/"manifest.json"))

def validate_prefix(row,key,pages,ck,hh):
    b=unpack(row)
    if (b["task"],b["pages_sha256"],b["checkpoint"],b["head"])!=(key,seal(pages),ck,hh):raise ValueError("PREFIX_BINDING")
    r=b["prefix"];state=0;parent=None
    if len(r["rows"])>len(pages)//2:raise ValueError("PREFIX_LENGTH")
    for i,line in enumerate(r["rows"]):
        x=unpack(line)
        if (x["page"],x["address"],x["source"],x["before"],x["parent"])!=(i,pages[i]["address"],seal(pages[i]),state,parent):raise ValueError("PREFIX_CHAIN")
        parent=line["sha256"]
        if x["after"] is None:
            if i!=len(r["rows"])-1 or not r["held"]:raise ValueError("PREFIX_HOLD")
        else:
            if x["after"] not in (0,1):raise ValueError("PREFIX_STATE")
            state=x["after"]
    if r["state"]!=state or r["tip"]!=parent or r["next"]!=(len(r["rows"])-int(r["held"])):raise ValueError("PREFIX_TIP")
    if not r["held"] and r["next"]!=len(pages)//2:raise ValueError("PREFIX_INCOMPLETE")
    return r

def consume(inp,out,anchor):
    if sha256_file(inp/"manifest.json")!=anchor:raise ValueError("MANIFEST")
    manifest=unpack(json.loads((inp/"manifest.json").read_text()))
    m,ck=native();hh=sha256_file(inp/"heads.pt")
    if ck!=manifest["checkpoint"] or hh!=manifest["head"] or sha256_file(inp/"prefix.json")!=manifest["prefix_sha"]:raise ValueError("ARTIFACT")
    raw=torch.load(inp/"heads.pt",map_location="cpu",weights_only=True)
    if raw["checkpoint"]!=ck:raise ValueError("HEAD_PARENT")
    h=heads(m);h.load_state_dict(raw["state_dict"],strict=True);h.eval();cal=manifest["calibration"]
    items=json.loads((inp/"prefix.json").read_text());by={x["task"]:x for x in items}
    if len(items)!=64 or len(by)!=64:raise ValueError("COVERAGE")
    scores={str(k):{"tasks":0,"accepted_correct":0,"accepted":0,"semantic_matches":0,"numeric_trace_matches":0,"pairs_correct":0,"calls":0,"reference_calls":0,"retries":0} for k in (4,8,16,32)}
    pair_ok={};journal=[]
    for key,p in tasks():
        prefix=validate_prefix(by[key],key,p,ck,hh)
        tail=walk(m,h,cal,p,start=prefix["next"],state=prefix["state"],parent=prefix["tip"]) if not prefix["held"] else {"rows":[],"state":prefix["state"],"held":True,"calls":0,"cost":0}
        joined=prefix["rows"]+tail["rows"]
        ref=walk(m,h,cal,p)
        accepted=not tail["held"] and len(joined)==len(p)
        ok=accepted and tail["state"]==truth(p)
        c=scores[str(len(p))];c["tasks"]+=1;c["accepted_correct"]+=int(ok);c["accepted"]+=int(accepted)
        c["semantic_matches"]+=int(semantic(joined)==semantic(ref["rows"]) and tail["state"]==ref["state"])
        c["numeric_trace_matches"]+=int(joined==ref["rows"]);c["calls"]+=prefix["calls"]+tail["calls"];c["reference_calls"]+=ref["calls"]
        c["retries"]+=sum(x["retry"] is not None for x in joined)
        pair_ok.setdefault(key.rsplit(":",1)[0],[]).append(ok)
        journal.append(envelope({"task":key,"prefix_sha":by[key]["sha256"],"accepted":accepted,"correct":ok,"suffix":tail["rows"],"reference_semantic":semantic(ref["rows"])}))
    for k,v in pair_ok.items():scores[k.split(":")[0]]["pairs_correct"]+=int(len(v)==2 and all(v))
    faults={}
    for fault in ("TRANSIENT_CONTEXT","CONTEXT_ZERO","PROTECTED_ZERO","BOTH_ZERO"):
        c={"tasks":8,"recovered_correct":0,"held":0,"retry_count":0,"calls":0}
        for i in range(8):
            p=make_pages(1040000+i,8);r=walk(m,h,cal,p,fault=fault)
            c["recovered_correct"]+=int(not r["held"] and r["state"]==truth(p));c["held"]+=int(r["held"]);c["retry_count"]+=sum(x["retry"] is not None for x in r["rows"]);c["calls"]+=r["calls"]
            journal.append(envelope({"fault":fault,"task":i,"result":r,"correct":not r["held"] and r["state"]==truth(p)}))
        faults[fault]=c
    vcs=0
    for length,c in scores.items():
        if c["accepted_correct"]>=15 and c["pairs_correct"]>=7 and c["semantic_matches"]==16:vcs=int(length)
        else:break
    if sha256_file(PROMOTED)!=ck:raise ValueError("CHECKPOINT_DRIFT")
    result=envelope({"schema":"janus.semantic_homeostasis.r45","status":"CONTROLLED_CROSS_RUNNER_RECOVERY_EXAM",
        "checkpoint":ck,"head":hh,"training":manifest["training"],"calibration":cal,"scores":scores,"faults":faults,
        "candidate_vcs_pages":vcs,"physical_context":m.config.context_length,"prefix_replay_in_resumed_path":0,
        "synthetic_fixed_protocol":True,"independent_evidence":False,"production_admitted":False,"durable_nimb":False,
        "paid_provider_calls":0,"journal_sha256":seal(journal)})
    out.mkdir(parents=True,exist_ok=False);save(out/"receipt.json",result);save(out/"journal.json",journal)
    print(json.dumps(result,sort_keys=True))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["produce","consume"]);p.add_argument("--out",type=Path,required=True);p.add_argument("--input",type=Path);p.add_argument("--anchor")
    a=p.parse_args()
    if a.mode=="produce":produce(a.out)
    else:consume(a.input,a.out,a.anchor)
