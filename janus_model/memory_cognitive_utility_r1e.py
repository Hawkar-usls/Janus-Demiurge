"""R1E isolated learned residual adapter and causal learned gate. Metrics only."""
import argparse,copy,json,random,time,statistics
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from janus_model import memory_cognitive_utility_r1c as c
from janus_model import memory_cognitive_utility_r1d as d
from janus_model.train_registry import batch_from,eval_loss,load_checkpoint,sha256_file
from janus_model.memory_cortex_growth import sealed,write_json
from janus_model.model import ByteTokenizer
require=c.require
REPLAY=d.REPLAY+(".janus/HABITAT_LINK.json",".janus/JANUS_ORGANISM_LINK.json")
ARMS=("copy","replay_kl")
class Plastic(nn.Module):
    def __init__(self):
        super().__init__()
        self.token=nn.Embedding(258,128);self.pos=nn.Embedding(128,128)
        self.block=nn.TransformerEncoderLayer(128,4,256,dropout=.0,batch_first=True,norm_first=True,activation="gelu")
        self.norm=nn.LayerNorm(128);self.out=nn.Linear(128,258,bias=False)
        nn.init.zeros_(self.out.weight)
    def forward(self,x):
        t=x.shape[1];p=torch.arange(t,device=x.device)
        z=self.token(x)+self.pos(p)[None,:,:]
        mask=torch.triu(torch.ones(t,t,dtype=torch.bool,device=x.device),diagonal=1)
        return self.out(self.norm(self.block(z,src_mask=mask)))
class Router(nn.Module):
    def __init__(self):
        super().__init__();self.embed=nn.Embedding(258,32);self.net=nn.Sequential(nn.Linear(32,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,x):
        z=self.embed(x);n=torch.arange(1,x.shape[1]+1,device=x.device)[None,:,None]
        return self.net(z.cumsum(1)/n).squeeze(-1)
class Model(nn.Module):
    def __init__(self,parent,adapter,router,mode):
        super().__init__();self.parent=parent;self.adapter=adapter;self.router=router;self.mode=mode;self.config=parent.config;self.active=0;self.total=0
    def forward(self,x,targets=None):
        base,_=self.parent(x)
        if self.mode=="off":z=base
        else:
            mask=torch.ones_like(x,dtype=torch.bool) if self.mode=="on" else self.router(x).sigmoid()>=.9
            self.active+=int(mask.sum());self.total+=mask.numel()
            z=base+self.adapter(x)*mask.unsqueeze(-1)
        return z,None if targets is None else F.cross_entropy(z.reshape(-1,258),targets.reshape(-1))
def data():
    ot,oc=c.make_data();dt,_,de=d.data()
    used={v for _,v,_ in ot+dt if len(v)>1}|{v for p in oc+de for v in p["values"] if len(v)>1}
    rng=random.Random(12630)
    def seq(alphabet,n):
        for _ in range(10000):
            v="".join(rng.choice(alphabet) for _ in range(n))
            if v not in used:used.add(v);return v
        raise ValueError("VALUE_SPACE_EXHAUSTED")
    train=[(f"n{i:04d}",c.KNOWN[i%len(c.KNOWN)] if i<128 else seq(c.KNOWN,2 if i<176 else 3 if i<458 else 4 if i<741 else 5),i%2) for i in range(1024)]
    fresh=[]
    for group in c.GROUPS:
        for i in range(12):
            if group=="familiar_single":v,z=rng.sample(c.KNOWN,2)
            elif group=="unfamiliar_characters":
                v,z=rng.sample(c.UNKNOWN,2) if i<6 else (seq(c.UNKNOWN,rng.randint(2,5)),seq(c.UNKNOWN,rng.randint(2,5)))
            else:v,z=seq(c.KNOWN,rng.randint(2,5)),seq(c.KNOWN,rng.randint(2,5))
            fresh.append({"id":f"r1e:{group}:{i}","group":group,"key":f"z{len(fresh):03d}","values":[v,z],"template":2+i%2 if group=="new_template" else i%2})
    values={v for _,v,_ in train if len(v)>1};tests={v for p in oc+de+fresh for v in p["values"] if len(v)>1}
    require(not values&tests and len(values)==896,"VALUE_LEAK")
    return train,oc,de,fresh
def weighted(logits,y):
    z=F.cross_entropy(logits.reshape(-1,258),y.reshape(-1),ignore_index=-100,reduction="none")
    w=(y.reshape(-1)!=-100).float()+(y.reshape(-1)==257).float()
    return (z*w).sum()/w.sum()
def train_adapter(parent,train,replay,seed,arm):
    torch.manual_seed(seed);a=Plastic();opt=torch.optim.AdamW(a.parameters(),lr=.001)
    rng=random.Random(seed);rg=torch.Generator().manual_seed(seed+100)
    start=time.perf_counter();cpu=time.process_time();losses=[];schedule=[]
    for step in range(1200):
        cap=458 if step<200 else len(train)
        ix=[rng.randrange(cap) for _ in range(32)];schedule.append(ix)
        x,y=c.batch([train[i] for i in ix]);rx,ry=batch_from(replay,4,128,rg)
        with torch.no_grad():b,_=parent(x)
        loss=weighted(b+a(x),y)
        if arm=="replay_kl":
            with torch.no_grad():teacher,_=parent(rx)
            logits=teacher+a(rx)
            ce=F.cross_entropy(logits.reshape(-1,258),ry.reshape(-1))
            kl=F.kl_div(F.log_softmax(logits,dim=-1),F.softmax(teacher,dim=-1),reduction="sum")/rx.numel()
            loss=loss+.5*ce+kl
        require(bool(torch.isfinite(loss)),"NONFINITE")
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(a.parameters(),1.,error_if_nonfinite=True);opt.step()
        losses.append(float(loss.detach()))
    a.eval();return a,{"steps":1200,"parameters":sum(p.numel() for p in a.parameters()),"first20":statistics.mean(losses[:20]),"last20":statistics.mean(losses[-20:]),"schedule":c.digest(schedule),"seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu,"tensor_digest":c.digest(c.tensors(a))}
def train_router(train,replay,seed):
    torch.manual_seed(seed+200);r=Router();opt=torch.optim.AdamW(r.parameters(),lr=.003)
    rng=random.Random(seed+300);rg=torch.Generator().manual_seed(seed+400)
    start=time.perf_counter();cpu=time.process_time()
    for _ in range(360):
        x,y=c.batch([train[rng.randrange(len(train))] for _ in range(16)])
        rx,_=batch_from(replay,4,128,rg)
        positive=r(x)[y!=-100];negative=r(rx)
        loss=(F.softplus(-positive).mean()+F.softplus(negative).mean())/2
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    r.eval();return r,{"steps":360,"parameters":sum(p.numel() for p in r.parameters()),"seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu,"tensor_digest":c.digest(c.tensors(r))}
@torch.no_grad()
def guard_rate(router,stream):
    rng=torch.Generator().manual_seed(12640);n=total=0
    for _ in range(24):
        x,_=batch_from(stream,8,128,rng);g=router(x).sigmoid()>=.9;n+=int(g.sum());total+=g.numel()
    return {"active":n,"total":total,"fraction":n/total}
@torch.no_grad()
def answer_gate(router,pairs):
    active=total=0
    for p in pairs:
        for v in p["values"]:
            x,y=c.batch([(p["key"],v,p["template"])])
            g=(router(x).sigmoid()>=.9)[y!=-100]
            active+=int(g.sum());total+=g.numel()
    return {"active":active,"total":total,"fraction":active/total}
@torch.no_grad()
def off_check(parent,adapter,router,anchor,pairs):
    m=Model(parent,adapter,router,"off").eval();rng=torch.Generator().manual_seed(1366);n=0
    for _ in range(24):
        x,_=batch_from(anchor,8,128,rng)
        require(torch.equal(parent(x)[0],m(x)[0]),"OFF_ANCHOR_DRIFT");n+=x.shape[0]
    for p in pairs:
        for v in p["values"]+[None]:
            x=torch.tensor([ByteTokenizer.encode(c.prompt(p["key"],v,p["template"]),bos=True)])
            require(torch.equal(parent(x)[0],m(x)[0]),"OFF_COPY_DRIFT");n+=1
    return n
def small(ex):
    return {k:v for k,v in ex.items() if k!="rows"}
def main():
    ap=argparse.ArgumentParser()
    for name in ("checkpoint","anchor","manifest","registry","out"):ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    parent,_=load_checkpoint(a.checkpoint,expected_sha256=c.PIN);parent.eval()
    for p in parent.parameters():p.requires_grad_(False)
    original=c.tensors(parent);manifest=json.loads(a.manifest.read_text());require(manifest["source_commit"]==d.REG,"MANIFEST")
    replay,r1=d.stream(a.registry,manifest,REPLAY);guard,r2=d.stream(a.registry,manifest,d.GUARD)
    require(not {x["sha256"] for x in r1}&{x["sha256"] for x in r2},"SOURCE_OVERLAP")
    train,prior,prior_d,fresh=data();models=[]
    for seed in (12631,12632):
        router,rt=train_router(train,replay,seed)
        local=[]
        for arm in ARMS:
            adapter,at=train_adapter(parent,train,replay,seed,arm);models.append((seed,arm,adapter,router,at,rt));local.append(at["schedule"])
        require(len(set(local))==1,"SCHEDULE_MISMATCH")
    anchor=torch.tensor(ByteTokenizer.encode(a.anchor.read_text(encoding="utf-8"),bos=True,eos=True),dtype=torch.long)
    with torch.no_grad():base=eval_loss(parent,anchor,24,8,1366)
    results=[]
    for seed,arm,adapter,router,at,rt in models:
        before=c.tensors(parent);off=off_check(parent,adapter,router,anchor,prior+prior_d+fresh)
        for mode in ("off","on","routed"):
            m=Model(parent,adapter,router,mode).eval()
            with torch.no_grad():loss=eval_loss(m,anchor,24,8,1366)
            active,total=m.active,m.total
            exams={name:d.metrics(m,pairs) for name,pairs in (("r1c",prior),("r1d",prior_d),("fresh",fresh))}
            g=exams["fresh"]["groups"];delta=loss/base-1
            gates={"familiar":g["familiar_single"]["exact_eos"]==24 and g["familiar_single"]["paired_eos"]==12,"combinations":g["new_combinations"]["exact_eos"]>=20 and g["new_combinations"]["paired_eos"]>=10,"retention":delta<=.01,"off_exact":True}
            row={"seed":seed,"arm":arm,"mode":mode,"adapter":at,"router":rt,"off_equal_sequences":off,"anchor_loss":loss,"anchor_relative_delta":delta,"anchor_gate":{"active":active,"total":total},"guard_gate":guard_rate(router,guard),"answer_gate":answer_gate(router,fresh),"exams":exams,"gates":gates}
            results.append(row);print("R1E_ARM="+json.dumps({**row,"exams":{k:small(v) for k,v in exams.items()}},sort_keys=True),flush=True)
        require(c.tensors(parent)==before==original,"PARENT_TENSOR_DRIFT")
    require(sha256_file(a.checkpoint)==c.PIN,"PARENT_FILE_DRIFT")
    result={"id":"MEMORY_CORTEX_R1E","status":"DEVELOPMENT_ONLY__NO_PROMOTION__BLIND_HOLD","checkpoint":c.PIN,"anchor_loss":base,"anchor_sha256":sha256_file(a.anchor),"data_sha256":c.digest({"train":train,"r1c":prior,"r1d":prior_d,"fresh":fresh}),"replay":r1,"guard":r2,"results":results,"base_immutable":True,"authority_delta":0,"production_weights_updated":False,"independent_qa_passed":False}
    write_json(a.out,sealed(result));print("R1E_SUMMARY="+json.dumps({k:v for k,v in result.items() if k!="results"},sort_keys=True),flush=True)
if __name__=="__main__":main()
