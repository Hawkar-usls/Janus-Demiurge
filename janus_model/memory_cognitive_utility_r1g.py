"""R1G: learned causal pointer; immutable JANUS parent, metrics-only."""
import argparse,hashlib,json,random,string,time,statistics
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from janus_model import memory_cognitive_utility_r1c as c
from janus_model import memory_cognitive_utility_r1d as d
from janus_model import memory_cognitive_utility_r1e as e
from janus_model import memory_cognitive_utility_r1f as f
from janus_model.train_registry import batch_from,eval_loss,load_checkpoint,sha256_file
from janus_model.memory_cortex_growth import sealed,write_json
from janus_model.model import ByteTokenizer
require=c.require
GROUPS=("familiar_single","new_combinations","unfamiliar_characters","new_template","long_values")
ARMS=("token_only","position_supervised")

class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(258,64)
        self.rnn=nn.GRU(64,96,num_layers=2,batch_first=True)
        self.query=nn.Linear(96,64);self.key=nn.Linear(96,64)
        self.stop=nn.Linear(96,1)
        self.last_attention=None
    def forward(self,x):
        b,t=x.shape
        z,_=self.rnn(self.embedding(x))
        score=self.query(z)@self.key(z).transpose(1,2)/8.
        future=torch.triu(torch.ones(t,t,dtype=torch.bool,device=x.device),diagonal=1)
        score=score.masked_fill(future,float("-inf"))
        att=score.softmax(-1)
        stop=self.stop(z).sigmoid()
        probs=torch.zeros(b,t,258,device=x.device,dtype=z.dtype)
        probs=probs.scatter_add(-1,x[:,None,:].expand(b,t,t),att*(1-stop))
        eos=F.one_hot(torch.full_like(x,257),258).to(z.dtype)
        probs=probs+stop*eos
        if not self.training:self.last_attention=att.detach()
        return probs.clamp_min(1e-12).log(),score

class Model(nn.Module):
    def __init__(self,parent,pointer,router,mode):
        super().__init__();self.parent=parent;self.pointer=pointer;self.router=router
        self.mode=mode;self.config=parent.config;self.active=0;self.total=0;self.last_gate=None
    def forward(self,x,targets=None):
        if self.mode=="off":return self.parent(x,targets)
        if self.mode=="on":z,_=self.pointer(x)
        else:
            base,_=self.parent(x)
            gate=self.router(x).sigmoid()>=.9
            self.last_gate=gate;self.active+=int(gate.sum());self.total+=gate.numel()
            if bool(gate.any()):
                learned,_=self.pointer(x)
                z=torch.where(gate.unsqueeze(-1),learned,base)
            else:z=base
        loss=None if targets is None else F.cross_entropy(z.reshape(-1,258),targets.reshape(-1))
        return z,loss

def prompt(key,value,fmt,note,others,slot,negative=False):
    """Fixture constructor only. Model.forward receives raw byte IDs, not spans."""
    qverbs=("copy ","value of ","repeat ","read ")
    nverbs=("describe ","explain ","discuss ","explain ")
    q=(nverbs if negative else qverbs)[fmt]+key+("?" if fmt==1 else "")
    fields=list(others);fields.insert(slot,(key,value))
    parts=[];cursor=0;target=[];dist=[]
    for k,v in fields:
        if v is None:continue
        prefix=(k+": " if fmt==1 else "["+k+"] " if fmt==3 else k+"=")
        if parts:cursor+=2
        span=list(range(cursor+len(prefix),cursor+len(prefix)+len(v)))
        if k==key:target=span
        else:dist.extend(span)
        parts.append(prefix+v);cursor+=len(prefix)+len(v)
    ctx="; ".join(parts)
    lead=note+("C:" if fmt==2 else "Q:"+q+"\nC:")
    pre=lead+ctx+("\nQ:"+q+"\nJANUS:" if fmt==2 else "\nJANUS:")
    offset=len(lead)+1
    target=[i+offset for i in target];dist=[i+offset for i in dist]
    require(len(ByteTokenizer.encode(pre,bos=True))+len(value or "")+1<=128,"CONTEXT_OVERFLOW")
    require("".join(chr(ByteTokenizer.encode(pre,bos=True)[i]) for i in target)==(value or ""),"FIXTURE_SPAN")
    return pre,target,dist

def val(rng,alphabet,n,reserved):
    for _ in range(10000):
        v="".join(rng.choice(alphabet) for _ in range(n))
        if len(v)==1 or v not in reserved:return v
    raise ValueError("VALUE_SPACE_EXHAUSTED")

def key(rng,n):
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(n))

def variants(p):
    return {mode:p["key"]+("x" if mode=="five" else "x"*(6+p["i"]%3) if mode=="long" else "") for mode in ("four","five","long")}

def make_exam():
    _,_,reserved=f.make_exam();reserved=set(reserved)
    rng=random.Random(12700);pairs=[]
    for group in GROUPS:
        for i in range(12):
            n=1 if group=="familiar_single" or group=="unfamiliar_characters" and i<6 else 6+i%3 if group=="long_values" else 2+i%4
            alphabet=c.UNKNOWN if group=="unfamiliar_characters" else c.KNOWN
            v=val(rng,alphabet,n,reserved)
            if n>1:reserved.add(v)
            w=val(rng,alphabet,n,reserved)
            while w==v:w=val(rng,alphabet,n,reserved)
            if n>1:reserved.add(w)
            idx=len(pairs)
            pairs.append({"id":f"r1g:{group}:{i}","group":group,"i":i,"key":"z"+string.ascii_lowercase[idx//26]+string.ascii_lowercase[idx%26]+"q","values":[v,w],"fmt":2+i%2 if group=="new_template" else i%2})
    keys={k for p in pairs for k in variants(p).values()}
    for p in pairs:
        others=[]
        for name in ("other","extra"):
            v=val(rng,c.KNOWN,3,reserved);reserved.add(v);others.append((name,v))
        p["others"]=others;p["slot"]=p["i"]%3;p["note"]="note "+str(800+p["i"])+"\n" if p["i"]%2 else ""
    return pairs,reserved,keys

def sample(rng,reserved,keys,step):
    n=rng.randint(1,3 if step<300 else 5)
    v=None if rng.random()<.1 else val(rng,c.KNOWN,n,reserved)
    k=key(rng,rng.randint(2,9))
    while k in keys:k=key(rng,rng.randint(2,9))
    others=[];used={k}|keys
    for _ in range(rng.randint(0,2)):
        o=key(rng,rng.randint(2,6))
        while o in used:o=key(rng,rng.randint(2,6))
        used.add(o);others.append((o,val(rng,c.KNOWN,rng.randint(1,5),reserved)))
    fmt=rng.randrange(2);note="note "+str(rng.randrange(1000))+"\n" if rng.random()<.5 else ""
    slot=rng.randrange(len(others)+1)
    p,sp,_=prompt(k,v,fmt,note,others,slot)
    neg,_,_=prompt(k,v,fmt,note,others,slot,True)
    return p,v or "",sp,neg

def batch(rows):
    xs=[];ys=[];ps=[]
    for p,v,span,*_ in rows:
        a=ByteTokenizer.encode(p,bos=True);b=ByteTokenizer.encode(v,eos=True)
        require(len(span)==len(b)-1,"INDEX_LABEL")
        xs.append((a+b)[:-1]);ys.append([-100]*(len(a)-1)+b)
        ps.append([-100]*(len(a)-1)+span+[-100])
    n=max(map(len,xs))
    return (torch.tensor([a+[0]*(n-len(a)) for a in xs]),torch.tensor([a+[-100]*(n-len(a)) for a in ys]),torch.tensor([a+[-100]*(n-len(a)) for a in ps]))

def fit(seed,arm,reserved,keys):
    torch.manual_seed(seed);m=Pointer();opt=torch.optim.AdamW(m.parameters(),lr=.001)
    rng=random.Random(seed+1000);losses=[];indices=[];h=hashlib.sha256()
    start=time.perf_counter();cpu=time.process_time()
    for step in range(1600):
        rows=[sample(rng,reserved,keys,step) for _ in range(16)]
        h.update(json.dumps(rows,separators=(",",":")).encode())
        x,y,p=batch(rows);z,score=m(x)
        yflat=y.reshape(-1)
        w=(yflat!=-100).float()+(yflat==257).float()
        token=(F.nll_loss(z.reshape(-1,258),yflat,ignore_index=-100,reduction="none")*w).sum()/w.sum()
        mask=p!=-100
        pos=F.cross_entropy(score[mask],p[mask]) if bool(mask.any()) else token*0.
        loss=token+(.5*pos if arm=="position_supervised" else 0.)
        require(bool(torch.isfinite(loss)),"NONFINITE_LOSS")
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        losses.append(float(token.detach()));indices.append(float(pos.detach()))
    m.eval()
    return m,{"steps":1600,"parameters":sum(p.numel() for p in m.parameters()),"first20_token":statistics.mean(losses[:20]),"last20_token":statistics.mean(losses[-20:]),"last20_index":statistics.mean(indices[-20:]),"schedule":h.hexdigest(),"seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu,"tensor_digest":c.digest(c.tensors(m))}

def train_router(replay,seed,reserved,keys):
    torch.manual_seed(seed+200);r=f.Router();opt=torch.optim.AdamW(r.parameters(),lr=.003)
    rng=random.Random(seed+300);rg=torch.Generator().manual_seed(seed+400);start=time.perf_counter()
    for step in range(480):
        rows=[sample(rng,reserved,keys,step+300) for _ in range(16)]
        x,y,_=batch(rows);rx,_=batch_from(replay,4,128,rg)
        positive=r(x)[y!=-100];negative=r(rx)
        ns=[ByteTokenizer.encode(row[3],bos=True) for row in rows];n=max(map(len,ns))
        nx=torch.tensor([a+[0]*(n-len(a)) for a in ns])
        hard=r(nx)[torch.arange(len(ns)),torch.tensor([len(a)-1 for a in ns])]
        loss=(F.softplus(-positive).mean()+F.softplus(negative).mean()+F.softplus(hard).mean())/3
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    r.eval();return r,{"steps":480,"parameters":sum(p.numel() for p in r.parameters()),"seconds":time.perf_counter()-start,"tensor_digest":c.digest(c.tensors(r))}

def probe(p,value,mode,negative=False):
    return prompt(variants(p)[mode],value,p["fmt"],p["note"],p["others"],p["slot"],negative)

@torch.no_grad()
def generate(m,pre,span,dist):
    x=torch.tensor([ByteTokenizer.encode(pre,bos=True)])
    out=[];eos=False;routes=[];att=None
    for step in range(16):
        z,_=m(x[:,-128:])
        if m.mode=="routed":routes.append(bool(m.last_gate[0,-1]))
        if step==0 and (m.mode=="on" or m.mode=="routed" and bool(m.last_gate[0,-1])):
            a=m.pointer.last_attention[0,-1,:]
            att={"target_mass":float(a[span].sum()) if span else 0.,"distractor_mass":float(a[dist].sum()) if dist else 0.,"target_per_byte":float(a[span].mean()) if span else None,"distractor_per_byte":float(a[dist].mean()) if dist else None}
        t=int(z[0,-1].argmax())
        if t==257:eos=True;break
        out.append(t);x=torch.cat((x,torch.tensor([[t]])),1)
    return ByteTokenizer.decode(out),eos,all(t<256 for t in out),routes,att,len(out)+int(eos)

def examine(m,pairs,mode):
    rows=[];start=time.perf_counter();cpu=time.process_time()
    for p in pairs:
        for v in p["values"]+[None]:
            pre,sp,dist=probe(p,v,mode)
            raw,eos,valid,routes,att,calls=generate(m,pre,sp,dist)
            rows.append({"id":p["id"],"group":p["group"],"present":v is not None,"exact_eos":v is not None and raw==v and eos and valid,"absent_eos":v is None and raw=="" and eos and valid,"route_active":sum(routes),"route_total":len(routes),"attention":att,"calls":calls,"output_hash":c.digest(raw)})
    groups={}
    for g in GROUPS:
        a=[r for r in rows if r["group"]==g];b=[r for r in a if r["present"]]
        groups[g]={"n":len(b),"exact_eos":sum(r["exact_eos"] for r in b),"paired_eos":sum(all(r["exact_eos"] for r in b if r["id"]==p["id"]) for p in pairs if p["group"]==g),"absent_eos":sum(r["absent_eos"] for r in a)}
    ats=[r["attention"] for r in rows if r["present"] and r["attention"] and r["attention"]["distractor_per_byte"] is not None]
    return {"groups":groups,"rows":rows,"absent_eos":sum(r["absent_eos"] for r in rows),"absent_n":len(pairs),"route_active":sum(r["route_active"] for r in rows),"route_total":sum(r["route_total"] for r in rows),"attention_n":len(ats),"target_per_byte":statistics.mean(a["target_per_byte"] for a in ats) if ats else None,"distractor_per_byte":statistics.mean(a["distractor_per_byte"] for a in ats) if ats else None,"forward_calls":sum(r["calls"] for r in rows),"seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu}

@torch.no_grad()
def hard_rate(router,pairs):
    n=0
    for p in pairs:
        pre,_,_=probe(p,p["values"][0],"long",True)
        x=torch.tensor([ByteTokenizer.encode(pre,bos=True)])
        n+=int(router(x)[0,-1].sigmoid()>=.9)
    return {"active":n,"n":len(pairs),"fraction":n/len(pairs)}

@torch.no_grad()
def off_check(parent,pointer,router,anchor,pairs):
    m=Model(parent,pointer,router,"off").eval();rng=torch.Generator().manual_seed(1366);n=0
    for _ in range(24):
        x,_=batch_from(anchor,8,128,rng)
        require(torch.equal(parent(x)[0],m(x)[0]),"OFF_ANCHOR_DRIFT");n+=x.shape[0]
    for p in pairs:
        for v in p["values"]+[None]:
            pre,_,_=probe(p,v,"long");x=torch.tensor([ByteTokenizer.encode(pre,bos=True)])
            require(torch.equal(parent(x)[0],m(x)[0]),"OFF_COPY_DRIFT");n+=1
    return n

def main():
    ap=argparse.ArgumentParser()
    for name in ("checkpoint","anchor","manifest","registry","out"):ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.mkldnn.enabled=False
    parent,_=load_checkpoint(a.checkpoint,expected_sha256=c.PIN);parent.eval()
    for p in parent.parameters():p.requires_grad_(False)
    original=c.tensors(parent);manifest=json.loads(a.manifest.read_text());require(manifest["source_commit"]==d.REG,"MANIFEST")
    replay,r1=d.stream(a.registry,manifest,e.REPLAY);guard,r2=d.stream(a.registry,manifest,d.GUARD)
    require(not {r["sha256"] for r in r1}&{r["sha256"] for r in r2},"SOURCE_OVERLAP")
    pairs,reserved,keys=make_exam()
    # Numerical primitive: scatter copy and EOS normalize; causal prefix invariant.
    torch.manual_seed(12700);toy=Pointer().eval()
    with torch.no_grad():
        xx=torch.tensor([[256,65,66,67]])
        zz,_=toy(xx);short,_=toy(xx[:,:3])
        require(torch.allclose(zz.exp().sum(-1),torch.ones(1,4),atol=1e-6),"PROBABILITY_MASS")
        require(torch.allclose(zz[:,:3],short,atol=1e-5),"CAUSAL_PREFIX")
    del toy
    models=[];repro=None
    for seed in (12701,12702):
        router,rt=train_router(replay,seed,reserved,keys);local=[]
        for arm in ARMS:
            pointer,pt=fit(seed,arm,reserved,keys);local.append(pt["schedule"])
            models.append((seed,arm,pointer,router,pt,rt))
            print("R1G_TRAIN="+json.dumps({"seed":seed,"arm":arm,"training":pt},sort_keys=True),flush=True)
            if seed==12701 and arm=="position_supervised":
                duplicate,dt=fit(seed,arm,reserved,keys)
                repro={"seed":seed,"arm":arm,"original":pt["tensor_digest"],"repeat":dt["tensor_digest"],"schedule_equal":pt["schedule"]==dt["schedule"],"tensor_equal":c.tensors(pointer)==c.tensors(duplicate),"repeat_seconds":dt["seconds"]}
                del duplicate
                print("R1G_REPRO="+json.dumps(repro,sort_keys=True),flush=True)
        require(len(set(local))==1,"SCHEDULE_MISMATCH")
    anchor=torch.tensor(ByteTokenizer.encode(a.anchor.read_text(encoding="utf-8"),bos=True,eos=True),dtype=torch.long)
    with torch.no_grad():base=eval_loss(parent,anchor,24,8,1366)
    results=[]
    for seed,arm,pointer,router,pt,rt in models:
        off=off_check(parent,pointer,router,anchor,pairs)
        for mode in ("off","on","routed"):
            m=Model(parent,pointer,router,mode).eval()
            with torch.no_grad():loss=eval_loss(m,anchor,24,8,1366)
            ag={"active":m.active,"total":m.total}
            tests={k:examine(m,pairs,k) for k in ("four","five","long")}
            long=tests["long"];g=long["groups"];delta=loss/base-1;hard=hard_rate(router,pairs)
            gates={"familiar":g["familiar_single"]["exact_eos"]==24 and g["familiar_single"]["paired_eos"]==12,"combinations":g["new_combinations"]["exact_eos"]>=20 and g["new_combinations"]["paired_eos"]>=10,"absent":long["absent_eos"]>=54,"retention":delta<=.01,"hard_negative":hard["fraction"]<=.05,"off_exact":True}
            row={"seed":seed,"arm":arm,"mode":mode,"pointer":pt,"router":rt,"off_equal_sequences":off,"anchor_loss":loss,"anchor_relative_delta":delta,"anchor_gate":ag,"guard_gate":e.guard_rate(router,guard),"hard_negative":hard,"exams":tests,"gates":gates}
            results.append(row);print("R1G_ARM="+json.dumps({**row,"exams":{k:{x:y for x,y in v.items() if x!="rows"} for k,v in tests.items()}},sort_keys=True),flush=True)
        require(c.tensors(parent)==original,"PARENT_TENSOR_DRIFT")
    require(sha256_file(a.checkpoint)==c.PIN,"PARENT_FILE_DRIFT")
    result={"id":"MEMORY_CORTEX_R1G","status":"DEVELOPMENT_ONLY__NO_PROMOTION__BLIND_HOLD","checkpoint":c.PIN,"anchor_loss":base,"anchor_sha256":sha256_file(a.anchor),"exam_sha256":c.digest(pairs),"replay":r1,"guard":r2,"reproducibility":repro,"results":results,"base_immutable":True,"authority_delta":0,"production_weights_updated":False,"independent_qa_passed":False}
    write_json(a.out,sealed(result));print("R1G_SUMMARY="+json.dumps({k:v for k,v in result.items() if k!="results"},sort_keys=True),flush=True)
if __name__=="__main__":main()
