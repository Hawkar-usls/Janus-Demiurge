"""R1F: positional forensics and compositional learning, immutable parent."""
import argparse,hashlib,json,random,time,statistics,string
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from janus_model import memory_cognitive_utility_r1c as c
from janus_model import memory_cognitive_utility_r1d as d
from janus_model import memory_cognitive_utility_r1e as e
from janus_model.train_registry import batch_from,eval_loss,load_checkpoint,sha256_file
from janus_model.memory_cortex_growth import sealed,write_json
from janus_model.model import ByteTokenizer
require=c.require

class Attention(nn.Module):
    def __init__(self,relative):
        super().__init__();self.relative=relative
        self.token=nn.Embedding(258,128)
        if not relative:self.pos=nn.Embedding(128,128)
        self.qkv=nn.Linear(128,384);self.mix=nn.Linear(128,128)
        self.n1=nn.LayerNorm(128);self.n2=nn.LayerNorm(128);self.norm=nn.LayerNorm(128)
        self.ff=nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,128))
        self.out=nn.Linear(128,258,bias=False);nn.init.zeros_(self.out.weight)
        self.last_attention=None
    def forward(self,x):
        b,t=x.shape;pos=torch.arange(t,device=x.device);z=self.token(x)
        if not self.relative:z=z+self.pos(pos)[None,:,:]
        q,k,v=self.qkv(self.n1(z)).reshape(b,t,3,4,32).permute(2,0,3,1,4).unbind(0)
        score=q@k.transpose(-1,-2)/(32**.5)
        dist=pos[:,None]-pos[None,:]
        if self.relative:score=score-dist[None,None,:,:]*torch.tensor([.25,.0625,.015625,.00390625],device=x.device)[None,:,None,None]
        score=score.masked_fill(dist[None,None,:,:]<0,float("-inf"))
        w=score.softmax(-1)
        if not self.training:self.last_attention=w.detach()
        z=z+self.mix((w@v).transpose(1,2).reshape(b,t,128))
        z=z+self.ff(self.n2(z))
        return self.out(self.norm(z))

class Router(nn.Module):
    def __init__(self):
        super().__init__();self.embed=nn.Embedding(258,32);self.conv=nn.Conv1d(32,48,5)
        self.head=nn.Sequential(nn.Linear(96,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,x):
        z=self.embed(x).transpose(1,2)
        z=F.gelu(self.conv(F.pad(z,(4,0)))).transpose(1,2)
        n=torch.arange(1,x.shape[1]+1,device=x.device)[None,:,None]
        return self.head(torch.cat((z,z.cumsum(1)/n),-1)).squeeze(-1)

def prompt(key,val,fmt,note="",before="",after="",negative=False):
    v=val or ""
    if fmt==0:q=("describe " if negative else "copy ")+key;ctx=key+"="+v
    elif fmt==1:q=("explain " if negative else "value of ")+key+"?";ctx=key+": "+v
    elif fmt==2:q=("discuss " if negative else "repeat ")+key;ctx=key+"="+v
    else:q=("explain " if negative else "read ")+key;ctx="["+key+"] "+v
    context=before+ctx+after
    pre=note+("C:"+context+"\nQ:"+q+"\nJANUS:" if fmt==2 else "Q:"+q+"\nC:"+context+"\nJANUS:")
    require(len(ByteTokenizer.encode(pre,bos=True))+len(v)+1<=128,"CONTEXT_OVERFLOW")
    # Analysis-only spans computed from generated fixture, never passed to model.
    start=pre.index(context)+len(before)+len(ctx)-len(v)+1
    distract=[]
    for text in (before,after):
        if text:
            base=pre.index(context)+(0 if text==before else len(before)+len(ctx))+1
            eq=text.index("=");end=text.index(";",eq) if ";" in text[eq:] else len(text)
            distract.extend(range(base+eq+1,base+end))
    return pre,list(range(start,start+len(v))),distract

def batch(examples):
    xs=[];ys=[]
    for p,v in examples:
        a=ByteTokenizer.encode(p,bos=True);b=ByteTokenizer.encode(v,eos=True);full=a+b
        xs.append(full[:-1]);ys.append([-100]*(len(a)-1)+b)
    n=max(map(len,xs))
    return torch.tensor([a+[0]*(n-len(a)) for a in xs]),torch.tensor([a+[-100]*(n-len(a)) for a in ys])

def make_exam():
    _,oc=c.make_data();_,_,od=d.data();_,_,_,oe=e.data()
    reserved={v for p in oc+od+oe for v in p["values"] if len(v)>1}
    rng=random.Random(12650);pairs=[]
    def value(alphabet,n):
        for _ in range(10000):
            v="".join(rng.choice(alphabet) for _ in range(n))
            if n==1 or v not in reserved:
                if n>1:reserved.add(v)
                return v
        raise ValueError("VALUE_SPACE_EXHAUSTED")
    for group in c.GROUPS:
        for i in range(12):
            a=c.UNKNOWN if group=="unfamiliar_characters" else c.KNOWN
            n=1 if group=="familiar_single" or (group=="unfamiliar_characters" and i<6) else 2+i%4
            v=value(a,n);w=value(a,n)
            while w==v:w=value(a,n)
            pairs.append({"id":f"r1f:{group}:{i}","group":group,"values":[v,w],"template":2+i%2 if group=="new_template" else i%2,"key":f"z{len(pairs):03d}"})
    return oe,pairs,reserved

def sample(rng,reserved,step):
    n=rng.randint(1,3 if step<200 else 5)
    while True:
        v="".join(rng.choice(c.KNOWN) for _ in range(n))
        if v not in reserved:break
    key="".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(2,9)))
    fmt=rng.randrange(2)
    note="note "+str(rng.randrange(1000))+"\n" if rng.random()<.5 else ""
    before="other="+''.join(rng.choice(c.KNOWN) for _ in range(3))+"; " if rng.random()<.5 and key!="other" else ""
    after="; extra="+''.join(rng.choice(c.KNOWN) for _ in range(3)) if rng.random()<.5 and key!="extra" else ""
    p,_,_=prompt(key,v,fmt,note,before,after)
    neg,_,_=prompt(key,v,fmt,note,before,after,True)
    return p,v,neg

def train_adapter(parent,replay,seed,relative,reserved):
    torch.manual_seed(seed);a=Attention(relative);opt=torch.optim.AdamW(a.parameters(),lr=.001)
    rng=random.Random(seed+1000);rg=torch.Generator().manual_seed(seed+100)
    losses=[];h=hashlib.sha256();start=time.perf_counter();cpu=time.process_time()
    for step in range(1200):
        rows=[sample(rng,reserved,step)[:2] for _ in range(32)]
        h.update(json.dumps(rows,separators=(",",":")).encode());x,y=batch(rows)
        rx,ry=batch_from(replay,4,128,rg)
        with torch.no_grad():base,_=parent(x);teacher,_=parent(rx)
        z=teacher+a(rx);ce=F.cross_entropy(z.reshape(-1,258),ry.reshape(-1))
        kl=F.kl_div(F.log_softmax(z,dim=-1),F.softmax(teacher,dim=-1),reduction="sum")/rx.numel()
        loss=e.weighted(base+a(x),y)+.5*ce+kl
        require(bool(torch.isfinite(loss)),"NONFINITE")
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(a.parameters(),1.,error_if_nonfinite=True);opt.step()
        losses.append(float(loss.detach()))
    a.eval()
    return a,{"steps":1200,"parameters":sum(p.numel() for p in a.parameters()),"first20":statistics.mean(losses[:20]),"last20":statistics.mean(losses[-20:]),"schedule":h.hexdigest(),"seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu,"tensor_digest":c.digest(c.tensors(a))}

def train_router(replay,seed,reserved):
    torch.manual_seed(seed+200);r=Router();opt=torch.optim.AdamW(r.parameters(),lr=.003)
    rng=random.Random(seed+300);rg=torch.Generator().manual_seed(seed+400);start=time.perf_counter();cpu=time.process_time()
    for step in range(360):
        rows=[sample(rng,reserved,step+200) for _ in range(16)]
        x,y=batch([(p,v) for p,v,_ in rows]);rx,_=batch_from(replay,4,128,rg)
        pos=r(x)[y!=-100];neg=r(rx)
        hard=torch.stack([r(torch.tensor([ByteTokenizer.encode(n,bos=True)]))[0,-1] for _,_,n in rows])
        loss=(F.softplus(-pos).mean()+F.softplus(neg).mean()+F.softplus(hard).mean())/3
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    r.eval();return r,{"steps":360,"parameters":sum(p.numel() for p in r.parameters()),"seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu,"tensor_digest":c.digest(c.tensors(r))}

def variant(p,i,mode,val):
    key=p["key"];note=before=after=""
    if mode=="five":key=key+"x"
    elif mode=="long":
        key=key+("x"*(6+i%3));note="note "+str(730+i)+"\n" if i%2 else ""
        before="other=K4M; " if i%3!=0 else ""
        after="; extra=C2A" if i%3!=1 else ""
    return prompt(key,val,p["template"],note,before,after)

@torch.no_grad()
def generate(model,p,span,dist):
    x=torch.tensor([ByteTokenizer.encode(p,bos=True)]);out=[];eos=False;routes=[];att=None
    for j in range(16):
        z,_=model(x[:,-128:])
        if model.mode=="routed":routes.append(bool(model.router(x[:,-128:])[0,-1].sigmoid()>=.9))
        if j==0 and model.mode!="off" and isinstance(model.adapter,Attention):
            w=model.adapter.last_attention[0,:,-1,:].mean(0)
            att={"target_mass":float(w[span].sum()) if span else 0.,"distractor_mass":float(w[dist].sum()) if dist else 0.,"target_per_byte":float(w[span].mean()) if span else None,"distractor_per_byte":float(w[dist].mean()) if dist else None}
        t=int(z[0,-1].argmax())
        if t==257:eos=True;break
        out.append(t);x=torch.cat((x,torch.tensor([[t]])),1)
    return ByteTokenizer.decode(out),eos,all(t<256 for t in out),routes,att,len(out)+int(eos)

def examine(model,pairs,mode):
    rows=[];start=time.perf_counter();cpu=time.process_time()
    for i,p in enumerate(pairs):
        for val in p["values"]+[None]:
            pre,span,dist=variant(p,i,mode,val)
            raw,eos,valid,routes,att,calls=generate(model,pre,span,dist)
            rows.append({"id":p["id"],"group":p["group"],"present":val is not None,"exact_eos":val is not None and raw==val and eos and valid,"prefix":val is not None and raw.startswith(val),"eos":eos,"absent_match":val is None and raw in p["values"],"route_active":sum(routes),"route_total":len(routes),"attention":att,"calls":calls,"output_hash":c.digest(raw)})
    groups={}
    for g in c.GROUPS:
        a=[r for r in rows if r["group"]==g];b=[r for r in a if r["present"]]
        groups[g]={"n":len(b),"exact_eos":sum(r["exact_eos"] for r in b),"paired_eos":sum(all(r["exact_eos"] for r in b if r["id"]==p["id"]) for p in pairs if p["group"]==g),"prefix":sum(r["prefix"] for r in b),"eos":sum(r["eos"] for r in a),"absent_match":sum(r["absent_match"] for r in a)}
    ats=[r["attention"] for r in rows if r["present"] and r["attention"] and r["attention"]["distractor_per_byte"] is not None]
    return {"groups":groups,"rows":rows,"route_active":sum(r["route_active"] for r in rows),"route_total":sum(r["route_total"] for r in rows),"attention_n":len(ats),"attention_target_per_byte":statistics.mean(a["target_per_byte"] for a in ats) if ats else None,"attention_distractor_per_byte":statistics.mean(a["distractor_per_byte"] for a in ats) if ats else None,"forward_calls":sum(r["calls"] for r in rows),"seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu}

@torch.no_grad()
def hard_rate(router,pairs):
    n=0
    for i,p in enumerate(pairs):
        pre,_,_=prompt(p["key"]+"longkey",p["values"][0],p["template"],"note 81\n","other=K4M; ","; extra=C2A",True)
        x=torch.tensor([ByteTokenizer.encode(pre,bos=True)]);n+=int(router(x)[0,-1].sigmoid()>=.9)
    return {"active":n,"n":len(pairs),"fraction":n/len(pairs)}
def summary(ex):return {k:v for k,v in ex.items() if k!="rows"}
def main():
    ap=argparse.ArgumentParser()
    for name in ("checkpoint","anchor","manifest","registry","prior","out"):ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    parent,_=load_checkpoint(a.checkpoint,expected_sha256=c.PIN);parent.eval()
    for p in parent.parameters():p.requires_grad_(False)
    original=c.tensors(parent);manifest=json.loads(a.manifest.read_text());require(manifest["source_commit"]==d.REG,"MANIFEST")
    replay,r1=d.stream(a.registry,manifest,e.REPLAY);guard,r2=d.stream(a.registry,manifest,d.GUARD)
    require(not {r["sha256"] for r in r1}&{r["sha256"] for r in r2},"SOURCE_OVERLAP")
    old,fresh,reserved=make_exam();etrain,_,_,_=e.data()
    prior=json.loads(a.prior.read_text());models=[]
    for seed in (12631,12632):
        baseline,bt=e.train_adapter(parent,etrain,replay,seed,"replay_kl")
        expected=[r["adapter"]["tensor_digest"] for r in prior["rows"] if r["seed"]==seed and r["arm"]=="replay_kl" and r["mode"]=="on"][0]
        router,rt=train_router(replay,seed,reserved)
        models.append((seed,"r1e_reproduction",baseline,router,{**bt,"expected_digest":expected,"reproduced":bt["tensor_digest"]==expected},rt))
        local=[]
        for rel in (False,True):
            ad,at=train_adapter(parent,replay,seed,rel,reserved);local.append(at["schedule"])
            models.append((seed,"dynamic_relative" if rel else "dynamic_absolute",ad,router,at,rt))
        require(len(set(local))==1,"SCHEDULE_MISMATCH")
    anchor=torch.tensor(ByteTokenizer.encode(a.anchor.read_text(encoding="utf-8"),bos=True,eos=True),dtype=torch.long)
    with torch.no_grad():base=eval_loss(parent,anchor,24,8,1366)
    results=[]
    for seed,arm,ad,router,at,rt in models:
        off=e.off_check(parent,ad,router,anchor,old+fresh)
        for mode in ("off","on","routed"):
            m=e.Model(parent,ad,router,mode).eval()
            with torch.no_grad():loss=eval_loss(m,anchor,24,8,1366)
            ag={"active":m.active,"total":m.total}
            tests={k:examine(m,fresh,k) for k in ("four","five","long")}
            if arm=="r1e_reproduction" and mode=="on":tests.update({"historical_four":examine(m,old,"four"),"historical_five":examine(m,old,"five")})
            g=tests["long"]["groups"];delta=loss/base-1;hard=hard_rate(router,fresh)
            gates={"familiar":g["familiar_single"]["exact_eos"]==24 and g["familiar_single"]["paired_eos"]==12,"combinations":g["new_combinations"]["exact_eos"]>=20 and g["new_combinations"]["paired_eos"]>=10,"retention":delta<=.01,"hard_negative":hard["fraction"]<=.05,"off_exact":True}
            row={"seed":seed,"arm":arm,"mode":mode,"adapter":at,"router":rt,"off_equal_sequences":off,"anchor_loss":loss,"anchor_relative_delta":delta,"anchor_gate":ag,"guard_gate":e.guard_rate(router,guard),"hard_negative":hard,"exams":tests,"gates":gates}
            results.append(row);print("R1F_ARM="+json.dumps({**row,"exams":{k:summary(v) for k,v in tests.items()}},sort_keys=True),flush=True)
        require(c.tensors(parent)==original,"PARENT_TENSOR_DRIFT")
    require(sha256_file(a.checkpoint)==c.PIN,"PARENT_FILE_DRIFT")
    result={"id":"MEMORY_CORTEX_R1F","status":"DEVELOPMENT_ONLY__NO_PROMOTION__BLIND_HOLD","checkpoint":c.PIN,"anchor_loss":base,"anchor_sha256":sha256_file(a.anchor),"exam_sha256":c.digest(fresh),"replay":r1,"guard":r2,"results":results,"base_immutable":True,"authority_delta":0,"production_weights_updated":False,"independent_qa_passed":False}
    write_json(a.out,sealed(result));print("R1F_SUMMARY="+json.dumps({k:v for k,v in result.items() if k!="results"},sort_keys=True),flush=True)
if __name__=="__main__":main()
