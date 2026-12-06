"""R1.6 controlled diagnostics: representation × sampling, matched per-arm budget.
Historical native core, paired interventions, no production admission.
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


from collections import Counter
REP=("context","byte")
SAMPLING=("random","balanced","paired")
CELLS=("known_range_known_template","novel_range_known_template","known_range_novel_template","novel_range_novel_template")
def pairs(skill,lo,hi,n,seed,exclude):
    rng=random.Random(seed);out=[]
    for _ in range(100000):
        if len(out)==n:return out
        if skill=="parity":
            x=rng.randrange(lo+(lo%2),hi,2);a,b=x,x+1
        else:
            a,b=sorted(rng.sample(range(lo,hi+1),2))
        k=(a,b)
        if k in exclude:continue
        exclude.add(k);out.append(k)
    raise ValueError("PAIR_CAPACITY")
def examples(skill,ps,templates,seed):
    rng=random.Random(seed);rs=[]
    for i,(a,b) in enumerate(ps):
        template=rng.choice(templates)
        # Same template, opposite correct label. No answer encoded in input.
        for label in (0,1):
            x,y=(a,b) if label==0 else (b,a)
            if skill=="parity":x=b if label==0 else a;y=0
            prompt="Q:"+TEMPLATES[skill][template].format(x=x,y=y)+"? Y/N:\nJANUS:"
            rs.append({"prompt":prompt,"answer":ord("Y" if label else "N"),"skill":skill,"label":label,"pair":i})
    return rs
def dataset(skill):
    seen=set()
    tr=pairs(skill,10,399,96,8129,seen)
    dev_k=pairs(skill,10,399,24,9151,seen);test_k=pairs(skill,10,399,32,11151,seen)
    dev_n=pairs(skill,400,699,24,9237,seen);test_n=pairs(skill,700,999,32,11237,seen)
    result={"train":examples(skill,tr,(0,1),14)}
    for split,k,n,novel in (("dev",dev_k,dev_n,2),("test",test_k,test_n,3)):
        result[split]={cell:examples(skill,ps,templates,71) for cell,ps,templates in zip(CELLS,(k,n,k,n),((0,1),(0,1),(novel,),(novel,)))}
    train_prompts={r["prompt"] for r in result["train"]}
    dev_prompts={r["prompt"] for rs in result["dev"].values() for r in rs}
    test_prompts={r["prompt"] for rs in result["test"].values() for r in rs}
    if train_prompts&dev_prompts or train_prompts&test_prompts or dev_prompts&test_prompts:raise ValueError("PROMPT_LEAK")
    return result
@torch.no_grad()
def represent(base,rs,rep):
    h,m,z,y=cache(base,rs)
    if h.shape[-1]!=256:raise ValueError("HISTORICAL_DIMENSION")
    if rep=="byte":
        seq=[ByteTokenizer.encode(r["prompt"],bos=True) for r in rs]
        ids=torch.tensor([s+[0]*(WIDTH-len(s)) for s in seq])
        valid=(ids<256)&m
        h=F.one_hot(ids.clamp(0,255),num_classes=256).float()*valid.unsqueeze(-1)
    elif rep!="context":raise ValueError("REPRESENTATION")
    return h,m,z,y
def batch_indices(n,mode,g):
    if n%2 or BATCH%2:raise ValueError("PAIR_SHAPE")
    if mode=="random":return torch.randint(n,(BATCH,),generator=g)
    if mode=="balanced":
        a=2*torch.randint(n//2,(BATCH//2,),generator=g)
        b=2*torch.randint(n//2,(BATCH//2,),generator=g)+1
        idx=torch.cat([a,b])
    elif mode=="paired":
        a=2*torch.randint(n//2,(BATCH//2,),generator=g);idx=torch.stack([a,a+1],1).flatten()
    else:raise ValueError("SAMPLER")
    return idx[torch.randperm(BATCH,generator=g)]
def metrics(mod,ds):
    r=evaluate_branch(mod,ds);n=r["n"]
    expected=r["expected"];pred=r["predicted"]
    if any(expected[i]==expected[i+1] for i in range(0,n,2)):raise ValueError("COUNTERFACTUAL_LABEL")
    r["pair_both_correct"]=sum(pred[i]==expected[i] and pred[i+1]==expected[i+1] for i in range(0,n,2))
    r["pairs"]=n//2;r["prediction_histogram"]={str(k):v for k,v in sorted(Counter(pred).items())}
    r["collapsed"]=max(Counter(pred).values())>=math.ceil(.95*n)
    return r
def compact(r):return {k:v for k,v in r.items() if k not in ("expected","predicted")}
def train_arm(base,skill,seed,rep,mode,tr,dev,test,folder):
    torch.manual_seed(seed);mod=Branch(base.config.d_model);opt=torch.optim.AdamW(mod.parameters(),lr=.0015);g=torch.Generator().manual_seed(seed)
    h,m,z,y=tr;hist=[];losses=[];batch_balanced=0
    save_module(mod,folder/"initial",skill)
    for step in range(1,UPDATES+1):
        idx=batch_indices(len(y),mode,g);balance=int((y[idx]==ord("Y")).sum())
        batch_balanced+=int(balance==BATCH//2)
        if mode!="random" and balance!=BATCH//2:raise ValueError("BATCH_BALANCE")
        mod.train();opt.zero_grad(set_to_none=True);q=mod(h[idx],m[idx],z[idx]);loss=F.cross_entropy(q,y[idx]);loss.backward();torch.nn.utils.clip_grad_norm_(mod.parameters(),1.);opt.step();losses.append(loss.item())
        if step%60==0:
            hist.append({"step":step,"train":compact(metrics(mod,tr)),"dev":{k:compact(metrics(mod,v)) for k,v in dev.items()},"manifest":save_module(mod,folder/f"step-{step}",skill)})
    dv=hist[-1]["dev"]
    forecast={"method":"DEV_FINAL_COLLAPSE_HEURISTIC","collapse":{k:v["collapsed"] for k,v in dv.items()},"qualified":all(qualifies(v) and v["pair_both_correct"]>=math.ceil(.6*v["pairs"]) for v in dv.values())}
    l.write(folder/"forecast.json",t.seal(forecast))
    result={k:metrics(mod,v) for k,v in test.items()}
    qual=all(qualifies(v) and v["pair_both_correct"]>=math.ceil(.6*v["pairs"]) for v in result.values())
    report={"skill":skill,"seed":seed,"representation":rep,"sampling":mode,"updates":UPDATES,"parameters":sum(x.numel() for x in mod.parameters()),"balanced_batches":batch_balanced,"history":hist,"forecast":forecast,"test":result,"qualified_test":qual,"teacher_qualified":qual and forecast["qualified"],"forecast_matches":sum(forecast["collapse"][k]==v["collapsed"] for k,v in result.items()),"losses":losses}
    l.write(folder/"report.json",t.seal(report));return mod,report
def route_data(d,split,cell=None):
    rs=[]
    for i,k in enumerate(SKILLS):
        for row in (d[k]["train"] if split=="train" else d[k][split][cell]):rs.append((row,i))
    n=len(rs)//2;offset={"train":0,"dev":1000,"test":2000}[split]
    for i in range(n):
        # Novel outside templates on test; no scope envelope during classifier score.
        q=(f"Explain evidence item {offset+i}." if split=="train" else f"Describe observation {offset+i}." if split=="dev" else f"Summarize the finding numbered {offset+i}.")
        rs.append(({"prompt":q,"answer":0},2))
    return rs
def train_router_diag(base,d,rep,seed,folder):
    torch.manual_seed(seed);mod=Router(base.config.d_model);opt=torch.optim.AdamW(mod.parameters(),lr=.002);g=torch.Generator().manual_seed(seed+7)
    rows=route_data(d,"train");h,m,_,_=represent(base,[r for r,_ in rows],rep);y=torch.tensor([v for _,v in rows])
    pools=[torch.where(y==k)[0] for k in range(3)]
    for _ in range(ROUTE_UPDATES):
        i=torch.cat([p[torch.randint(len(p),(6,),generator=g)] for p in pools]);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(mod(h[i],m[i]),y[i]);loss.backward();opt.step()
    mod.eval()
    def score(split,cell):
        rr=route_data(d,split,cell);hh,mm,_,_=represent(base,[r for r,_ in rr],rep);yy=torch.tensor([v for _,v in rr])
        with torch.no_grad():cf,idx=mod(hh,mm).softmax(-1).max(-1)
        pred=torch.where(cf>=.8,idx,torch.full_like(idx,2))
        return {"correct":int((pred==yy).sum()),"n":len(rr),"by_class":[int(((pred==k)&(yy==k)).sum()) for k in range(3)],"class_counts":[int((yy==k).sum()) for k in range(3)],"outside_false_accept":int(((pred!=2)&(yy==2)).sum())}
    result={"representation":rep,"seed":seed,"updates":ROUTE_UPDATES,"manifest":save_module(mod,folder,"router"),"dev":{k:score("dev",k) for k in CELLS},"test":{k:score("test",k) for k in CELLS}}
    l.write(folder/"report.json",t.seal(result));return result
def prior_summary(root):
    exam=l.read_json(root/"exam.json")
    if not t.verified(exam) or exam["sha256"]!="cb2dd95722552ee9b7983233f58bc2b87000c46d9d122f640b7c24e09ac0d71b":raise ValueError("PRIOR_EXAM")
    results=[]
    for seed in SEEDS:
        for skill in SKILLS:
            r=l.read_json(root/str(seed)/skill/"report.json")
            if not t.verified(r) or r["seed"]!=seed or r["skill"]!=skill:raise ValueError("PRIOR_REPORT")
            results.append({"seed":seed,"skill":skill,"history":r["history"],"last_loss":r["losses"][-1],"seal":r["sha256"]})
    return {"exam":exam["sha256"],"branches":results}
@torch.no_grad()
def guard(base,original):
    contract=contract_identity();g=torch.Generator().manual_seed(contract["anchor"]["seed"]);stream=tokens(DEFAULT_ANCHOR);exact=0
    for _ in range(EVAL_BATCHES):
        x,y=batch_from(stream,EVAL_BATCH_SIZE,base.config.context_length,g);z,loss=base(x,y);zz,ll=base(x,y)
        exact+=int(torch.equal(z,zz) and torch.equal(loss,ll))
    core=sum(torch.equal(v,base.state_dict()[k]) for k,v in original.items())
    if core!=len(original) or exact!=EVAL_BATCHES:raise ValueError("CORE_PROTECTION")
    return {"core_exact":core,"core_count":len(original),"anchor_exact":exact,"anchor_count":EVAL_BATCHES,"scope":"FROZEN_CORE_ONLY_NO_ACTIVATION"}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--prior",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    c.configure();base,source=recall(a.archive);base.eval();base.requires_grad_(False)
    original={k:v.clone() for k,v in base.state_dict().items()};d={k:dataset(k) for k in SKILLS};prior=prior_summary(a.prior);l.write(a.out/"prior-diagnostics.json",t.seal(prior))
    reports=[];routers=[]
    for rep in REP:
        for skill in SKILLS:
            ds=d[skill];tr=represent(base,ds["train"],rep);dev={k:represent(base,v,rep) for k,v in ds["dev"].items()};test={k:represent(base,v,rep) for k,v in ds["test"].items()}
            for seed in SEEDS:
                for mode in SAMPLING:
                    _,r=train_arm(base,skill,seed,rep,mode,tr,dev,test,a.out/rep/skill/str(seed)/mode);reports.append(r)
        for seed in SEEDS:routers.append(train_router_diag(base,d,rep,seed,a.out/rep/"router"/str(seed)))
    protection=guard(base,original);qualified=sum(r["teacher_qualified"] for r in reports)
    groups=[]
    for rep in REP:
        for mode in SAMPLING:
            rr=[r for r in reports if r["representation"]==rep and r["sampling"]==mode]
            groups.append({"representation":rep,"sampling":mode,"arms":len(rr),"qualified":sum(r["teacher_qualified"] for r in rr),"test":{k:{"correct":sum(r["test"][k]["correct"] for r in rr),"n":sum(r["test"][k]["n"] for r in rr),"collapsed_arms":sum(r["test"][k]["collapsed"] for r in rr),"pair_both_correct":sum(r["test"][k]["pair_both_correct"] for r in rr),"pairs":sum(r["test"][k]["pairs"] for r in rr)} for k in CELLS}})
    summary=t.seal({"schema":"janus.temporal.semantic.discrimination.exam.v1","source":source,"prior_exam":prior["exam"],"groups":groups,"qualified_teachers":qualified,"branch_updates":sum(r["updates"] for r in reports),"router_updates":sum(r["updates"] for r in routers),"forecast_matches":sum(r["forecast_matches"] for r in reports),"forecast_count":len(reports)*len(CELLS),"protection":protection,"routers":routers,"gate":"RESEARCH_CANDIDATES" if qualified else "HOLD","promotion_authority":False,"limitations":["Same frozen base logits in both representation arms; byte features replace contextual features only","Sampling paired vs balanced controls co-occurrence, not special loss; equal updates per arm, aggregate increased","Authored English numeric tasks; same evaluation pairs intentionally reused across template conditions","Four cells assess range/template separately; no independent external exam","No adapter activation, no transfer or native promotion; forecast heuristic"]})
    l.write(a.out/"exam.json",summary);print("TEMPORAL_SEMANTIC_DISCRIMINATION="+t.canonical(summary).decode(),flush=True)
if __name__=="__main__":main()
