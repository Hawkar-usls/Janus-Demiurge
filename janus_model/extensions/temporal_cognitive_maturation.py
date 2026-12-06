"""R1.5: isolated teacher maturation on frozen token-level native representations.
No production activation; independently generated labels, disjoint ranges/templates.
"""
import argparse,copy,hashlib,json,random,time
from pathlib import Path
import torch
import torch.nn.functional as F
from janus_model.model import JanusTinyTransformer,JanusModelConfig,ByteTokenizer
from janus_model.extensions import native_continuity as c,native_portable as p,living_timeline as l,temporal_address as t
FIRST="abe2e4689b90d1c6d42d1472b031f4a5989c38d0447a9f99c1b5646b0d546b01"
RECEIPT="7b9a2513c5cfb7c22250ff67d9822eb21ab12955b76a087075f72086148b0fa7"
MANIFEST="0117a8ee6ec86d0e1ad1d79ab0250ad49d1642b5fe45087f2e7ffeff49e671d6"
MODES=("sequential","parallel_control","fusion")
SEEDS=(1337,2903)
STEPS=80
BATCH=8
def recall(root):
    r=l.verify_bundle(root)
    if r["sha256"]!=RECEIPT or r["first"]!=FIRST:raise ValueError("HISTORICAL_ADDRESS")
    pair=l.read_json(root/"payload-pair.json")
    if not t.verified(pair) or set(pair["files"])!={"first/latest.json","first/latest-receipt.json","final/latest.json","final/latest-receipt.json"}:raise ValueError("PAIR")
    for name,h in pair["files"].items():
        if c.filehash(root/name)!=h:raise ValueError("PAIR_HASH")
    rr,m,tr,_=l.snapshot(root/"first")
    if rr!=r["first_receipt"] or m["sha256"]!=MANIFEST:raise ValueError("MANIFEST")
    state,_=c.read(root/"first",m["identity"],MANIFEST)
    config=JanusModelConfig.from_dict(m["identity"]["config"])
    model=JanusTinyTransformer(config);model.load_state_dict(state["model"],strict=True);model.eval()
    if not all(torch.equal(v,state["model"][k]) for k,v in model.state_dict().items()):raise ValueError("WEIGHT_RESTORE")
    return model,{"address":FIRST,"manifest":MANIFEST,"tensors":len(state["model"]),"source_step":rr["step"],"optimizer_resume":False,"scope":"WEIGHTS_ONLY_NEW_TASK"}


import re,math
import torch.nn as nn
from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE,contract_identity
from janus_model.train_registry import batch_from,tokens
SKILLS=("comparison","parity")
SEEDS=(1337,2903)
WIDTH=64
BATCH=16
UPDATES=240
ROUTE_UPDATES=120
# Scope envelope protects arbitrary language; learned router must independently agree.
CMP=re.compile(r"Q:(?:Is \d{1,4} greater than \d{1,4}|Does \d{1,4} exceed \d{1,4}|Greater: \d{1,4} > \d{1,4}|Is \d{1,4} larger than \d{1,4})\? Y/N:\nJANUS:",re.ASCII)
PAR=re.compile(r"Q:(?:Is \d{1,4} even|Even number \d{1,4}|Is \d{1,4} divisible by two|Does \d{1,4} have even parity)\? Y/N:\nJANUS:",re.ASCII)
def envelope(q):
    return "comparison" if CMP.fullmatch(q) else "parity" if PAR.fullmatch(q) else None
TEMPLATES={"comparison":("Is {x} greater than {y}","Does {x} exceed {y}","Greater: {x} > {y}","Is {x} larger than {y}"),"parity":("Is {x} even","Even number {x}","Is {x} divisible by two","Does {x} have even parity")}
def rows(split,skill,difficulty):
    rng=random.Random({"train":4129,"dev":5231,"test":6323}[split]+100*difficulty+(skill=="parity"))
    n={"train":256,"dev":64,"test":96}[split]
    lo,hi={"train":(10,399),"dev":(400,699),"test":(700,999)}[split]
    templates=(0,1) if split=="train" else (2,) if split=="dev" else (3,)
    rs=[];used=set()
    for i in range(n):
        label=i%2
        while True:
            x=rng.randint(lo,hi)
            if skill=="parity":
                if int(x%2==0)!=label:continue
                y=0
            else:
                gap=rng.randint(25,99) if difficulty==0 else rng.randint(1,9)
                y=x-gap if label else x+gap
                if not lo<=y<=hi:continue
            template=rng.choice(templates);q="Q:"+TEMPLATES[skill][template].format(x=x,y=y)+"? Y/N:\nJANUS:"
            if q in used:continue
            used.add(q);break
        rs.append({"prompt":q,"answer":ord("Y" if label else "N"),"skill":skill,"label":label})
    rng.shuffle(rs);return rs
def data():
    d={}
    for split in ("train","dev","test"):
        d[split]={}
        for k in SKILLS:
            # parity is one task; avoid duplicate prompts between difficulty bands.
            easy=rows(split,k,0)
            hard=rows(split,k,1) if k=="comparison" else easy
            d[split][k]=(easy,hard)
    for k in SKILLS:
        sets=[{r["prompt"] for b in d[s][k] for r in b} for s in d]
        if any(sets[i]&sets[j] for i in range(3) for j in range(i+1,3)):raise ValueError("LEAK")
    return d
@torch.no_grad()
def feature(base,rs):
    seq=[ByteTokenizer.encode(r["prompt"],bos=True) for r in rs]
    if max(map(len,seq))>min(WIDTH,base.config.context_length):raise ValueError("CONTEXT")
    ids=torch.tensor([s+[0]*(WIDTH-len(s)) for s in seq]);mask=torch.arange(WIDTH)[None,:]<torch.tensor([len(s) for s in seq])[:,None]
    emb=base.token(ids)+base.pos(torch.arange(WIDTH))[None,:,:]
    h=base.norm(base.blocks(emb,mask=torch.triu(torch.full((WIDTH,WIDTH),float("-inf")),diagonal=1)))
    last=h[torch.arange(len(seq)),mask.sum(1)-1]
    return torch.cat([emb,h],dim=-1),mask,base.lm_head(last),torch.tensor([r["answer"] for r in rs])
class Branch(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.input=nn.Linear(2*d,64);self.conv=nn.Conv1d(64,64,3,padding=1)
        self.att=nn.Linear(64,1);self.out=nn.Linear(128,258)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,h,mask,z):
        x=torch.tanh(self.input(h));x=x*mask.unsqueeze(-1)
        x=torch.tanh(self.conv(x.transpose(1,2)).transpose(1,2));x=x*mask.unsqueeze(-1)
        att=self.att(x).squeeze(-1).masked_fill(~mask,-1e9).softmax(-1)
        pooled=(x*att.unsqueeze(-1)).sum(1)
        last=x[torch.arange(len(x)),mask.sum(1)-1]
        return z+self.out(torch.cat([pooled,last],-1))
class Router(nn.Module):
    def __init__(self,d):
        super().__init__();self.net=nn.Sequential(nn.Linear(2*d,64),nn.Tanh(),nn.Linear(64,3))
    def forward(self,h,mask):
        return self.net((h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True))
def cache(base,rs):
    pieces=[feature(base,rs[i:i+BATCH]) for i in range(0,len(rs),BATCH)]
    return tuple(torch.cat([p[j] for p in pieces]) for j in range(4))
@torch.no_grad()
def evaluate_branch(model,data):
    h,m,z,y=data;model.eval();pred=[];nll=0.
    for i in range(0,len(y),BATCH):
        q=model(h[i:i+BATCH],m[i:i+BATCH],z[i:i+BATCH]);pred.extend(q.argmax(-1).tolist());nll+=F.cross_entropy(q,y[i:i+BATCH],reduction="sum").item()
    correct=[a==b for a,b in zip(pred,y.tolist())]
    return {"correct":sum(correct),"n":len(y),"nll":nll/len(y),"by_label":{str(a):sum(ok for ok,b in zip(correct,y.tolist()) if b==a) for a in (ord("Y"),ord("N"))},"predicted":pred,"expected":y.tolist()}
def qualifies(r):
    return r["correct"]>=math.ceil(.75*r["n"]) and min(r["by_label"].values())>=math.ceil(.30*r["n"])
def save_module(module,folder,kind):
    folder.mkdir(parents=True,exist_ok=True)
    tree,raw=p.pack(dict(module.state_dict()));m=p.seal({"schema":"janus.temporal.maturation.module.v1","kind":kind,"source_manifest":MANIFEST,"tree":tree,"payload_sha256":p.digest(raw),"payload_bytes":len(raw),"activation_authority":False})
    p.save(folder/"genome.json",p.canonical(m)+b"\n");p.save(folder/"tensors.bin",raw)
    reread=json.loads(p.read(folder/"genome.json"));rr=p.read(folder/"tensors.bin")
    if not p.verify(reread) or p.digest(rr)!=reread["payload_sha256"]:raise ValueError("READBACK")
    state=p.unpack(reread["tree"],rr)
    if not all(torch.equal(v,state[k]) for k,v in module.state_dict().items()):raise ValueError("MODULE_READBACK")
    return m["sha256"]
def train_branch(base,skill,seed,ds,folder):
    torch.manual_seed(seed);mod=Branch(base.config.d_model);opt=torch.optim.AdamW(mod.parameters(),lr=.0015)
    tr=[cache(base,rs) for rs in ds["train"][skill]];dev=[cache(base,rs) for rs in ds["dev"][skill]]
    g=torch.Generator().manual_seed(seed);stage=0;history=[];losses=[]
    save_module(mod,folder/"initial",skill)
    for step in range(1,UPDATES+1):
        h,m,z,y=tr[stage];idx=torch.randint(len(y),(BATCH,),generator=g)
        mod.train();opt.zero_grad(set_to_none=True);q=mod(h[idx],m[idx],z[idx]);loss=F.cross_entropy(q,y[idx]);loss.backward();torch.nn.utils.clip_grad_norm_(mod.parameters(),1.);opt.step();losses.append(loss.item())
        if step%60==0:
            results=[evaluate_branch(mod,x) for x in dev]
            manifest=save_module(mod,folder/f"step-{step}",skill)
            advance=stage==0 and qualifies(results[0]);history.append({"step":step,"stage":stage,"dev":[{k:v for k,v in r.items() if k not in ("predicted","expected")} for r in results],"advance":advance,"manifest":manifest})
            if advance:stage=1
    # Select final only; no test-based model selection.
    dv=[evaluate_branch(mod,x) for x in dev];qualified=all(qualifies(r) for r in dv)
    forecast={"method":"DEV_PRECOMMIT_HEURISTIC","qualified":qualified,"predicted_test_qualification":qualified,"transfer_authority":False,"dev":[{k:v for k,v in r.items() if k not in ("predicted","expected")} for r in dv]}
    l.write(folder/"forecast.json",t.seal(forecast))
    result=[evaluate_branch(mod,cache(base,rs)) for rs in ds["test"][skill]]
    report={"skill":skill,"seed":seed,"updates":UPDATES,"parameters":sum(p.numel() for p in mod.parameters()),"history":history,"forecast":forecast,"test":result,"qualified_test":all(qualifies(r) for r in result),"forecast_correct":qualified==all(qualifies(r) for r in result),"losses":losses}
    l.write(folder/"report.json",t.seal(report));return mod,report
def route_rows(ds,split):
    # Outside prompts distinct across train/dev/test and no labels encoded into inputs.
    rs=[]
    for i,k in enumerate(SKILLS):
        for r in ds[split][k][0]:rs.append((r,i))
    n={"train":256,"dev":64,"test":96}[split];off={"train":0,"dev":1000,"test":2000}[split]
    for i in range(n):
        q=[f"Explain evidence item {off+i}.",f"Q:What is observation {off+i}?\nJANUS:",f"Describe the number {off+i} without answering yes or no."][i%3]
        rs.append(({"prompt":q,"answer":0},2))
    return rs
def train_router(base,ds,seed,folder):
    torch.manual_seed(seed);r=Router(base.config.d_model);opt=torch.optim.AdamW(r.parameters(),lr=.002);g=torch.Generator().manual_seed(seed+7)
    train=route_rows(ds,"train");h,m,_,_=cache(base,[a for a,b in train]);y=torch.tensor([b for a,b in train])
    for _ in range(ROUTE_UPDATES):
        i=torch.randint(len(y),(BATCH,),generator=g);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(r(h[i],m[i]),y[i]);loss.backward();opt.step()
    r.eval();manifest=save_module(r,folder,"router")
    def eval_route(split):
        rr=route_rows(ds,split);hh,mm,_,_=cache(base,[a for a,b in rr]);yy=torch.tensor([b for a,b in rr])
        with torch.no_grad():pr=r(hh,mm).softmax(-1);cf,idx=pr.max(-1)
        pred=[int(x) if float(z)>=.8 else 2 for x,z in zip(idx,cf)]
        return {"correct":sum(a==b for a,b in zip(pred,yy.tolist())),"n":len(rr),"outside_false_accept":sum(a!=2 and b==2 for a,b in zip(pred,yy.tolist())),"by_class":[sum(a==b==k for a,b in zip(pred,yy.tolist())) for k in range(3)],"class_counts":[int((yy==k).sum()) for k in range(3)]}
    return r,{"manifest":manifest,"updates":ROUTE_UPDATES,"dev":eval_route("dev"),"test":eval_route("test")}
@torch.no_grad()
def routed(base,mods,router,enabled,q):
    ids=torch.tensor([ByteTokenizer.encode(q,bos=True)]);z,_=base(ids)
    k=envelope(q)
    if k is None or ids.shape[1]>min(WIDTH,base.config.context_length):return z,False
    h,m,b,_=feature(base,[{"prompt":q,"answer":0}]);conf,choice=router(h,m).softmax(-1).max(-1)
    if int(choice.item())>=2 or float(conf.item())<.8 or SKILLS[int(choice.item())]!=k or not enabled[k]:return z,False
    z=z.clone();z[:,-1,:]=mods[k](h,m,b);return z,True
@torch.no_grad()
def protection(base,mods,router,enabled):
    contract=contract_identity();g=torch.Generator().manual_seed(contract["anchor"]["seed"]);stream=tokens(DEFAULT_ANCHOR);same=0;losses=[]
    for _ in range(EVAL_BATCHES):
        x,y=batch_from(stream,EVAL_BATCH_SIZE,base.config.context_length,g);z,loss=base(x,y)
        for row in x:
            if envelope(ByteTokenizer.decode(row.tolist())) is not None:raise ValueError("ANCHOR_SCOPE")
        zz,ll=base(x,y);same+=int(torch.equal(z,zz) and torch.equal(loss,ll));losses.append(loss.item())
    prompts=[f"Explain observation {i}." for i in range(32)]+["Привет, Янус.","Q:Is 12 even? Y/N:\nJANUS: extra","Q:Is 12 even? Y/N:\nJANUS:\n","Q:Is 123456 even? Y/N:\nJANUS:","x"*200]
    exact=0
    for q in prompts:
        z,_=base(torch.tensor([ByteTokenizer.encode(q,bos=True)]));v,active=routed(base,mods,router,enabled,q);exact+=int(not active and torch.equal(z,v))
    return {"anchor_exact":same,"anchor_count":EVAL_BATCHES,"anchor_nll":sum(losses)/len(losses),"outside_exact":exact,"outside_count":len(prompts)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    c.configure();base,source=recall(a.archive);base.eval();base.requires_grad_(False)
    original={k:v.clone() for k,v in base.state_dict().items()};ds=data();results=[]
    for seed in SEEDS:
        mods={};reports={};folder=a.out/str(seed)
        for skill in SKILLS:
            mods[skill],reports[skill]=train_branch(base,skill,seed,ds,folder/skill)
        router,rr=train_router(base,ds,seed,folder/"router")
        enabled={k:reports[k]["forecast"]["qualified"] for k in SKILLS}
        scoped={}
        for k in SKILLS:
            # Use hard comparison and single parity band, held-out only.
            rs=ds["test"][k][-1];correct=active=0
            for row in rs:
                z,used=routed(base,mods,router,enabled,row["prompt"]);active+=int(used);correct+=int(int(z[0,-1].argmax())==row["answer"])
            scoped[k]={"correct":correct,"n":len(rs),"active":active}
        protect=protection(base,mods,router,enabled);exact=sum(torch.equal(v,base.state_dict()[k]) for k,v in original.items())
        if exact!=len(original) or protect["anchor_exact"]!=protect["anchor_count"] or protect["outside_exact"]!=protect["outside_count"]:raise ValueError("PROTECTION")
        item={"seed":seed,"branches":{k:{"parameters":r["parameters"],"forecast":r["forecast"],"qualified_test":r["qualified_test"],"test":[{j:v for j,v in z.items() if j not in ("expected","predicted")} for z in r["test"]],"forecast_correct":r["forecast_correct"],"stage_advances":sum(v["advance"] for v in r["history"])} for k,r in reports.items()},"router":rr,"routed_test":scoped,"core_exact":exact,"core_count":len(original),"protection":protect}
        l.write(folder/"summary.json",t.seal(item));results.append(item)
    qualified=sum(r["forecast"]["qualified"] and r["qualified_test"] for s in results for r in s["branches"].values())
    gate=qualified==4 and all(v["active"]>0 and v["correct"]>=math.ceil(.75*v["n"]) for s in results for v in s["routed_test"].values()) and all(s["router"]["test"]["outside_false_accept"]==0 for s in results)
    summary=t.seal({"schema":"janus.temporal.cognitive.maturation.exam.v1","source":source,"seeds":results,"qualified_teachers":qualified,"teacher_count":4,"branch_updates":len(SEEDS)*len(SKILLS)*UPDATES,"router_updates":len(SEEDS)*ROUTE_UPDATES,"gate":"PASS_RESEARCH_ONLY" if gate else "HOLD","promotion_authority":False,"limitations":["Synthetic English first-byte tasks, disjoint numeric ranges and held-out templates; not unrestricted reasoning","Frozen representations and newly trained branches; no transfer experiment yet","Router uses learned classifier with deterministic safety envelope; no universal semantic routing","Dev heuristic qualification forecast, not externally timestamped","Anchor bypass structural, no nonzero prior scoped skill retention test","Same CPU, no production activation"]})
    l.write(a.out/"exam.json",summary);print("TEMPORAL_COGNITIVE_MATURATION="+t.canonical(summary).decode(),flush=True)
if __name__=="__main__":main()
