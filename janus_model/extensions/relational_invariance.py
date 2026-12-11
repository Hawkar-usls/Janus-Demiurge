"""R1.8: separate shared operand identity, relation features and decision.
Factorial template diversity and numeric auxiliary supervision, no arithmetic at inference.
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



import math
import torch.nn as nn
def save_module(module,folder,kind):
    folder.mkdir(parents=True,exist_ok=True)
    tree,raw=p.pack(dict(module.state_dict()));m=p.seal({"schema":"janus.temporal.maturation.module.v1","kind":kind,"source_manifest":MANIFEST,"tree":tree,"payload_sha256":p.digest(raw),"payload_bytes":len(raw),"activation_authority":False})
    p.save(folder/"genome.json",p.canonical(m)+b"\n");p.save(folder/"tensors.bin",raw)
    reread=json.loads(p.read(folder/"genome.json"));rr=p.read(folder/"tensors.bin")
    if not p.verify(reread) or p.digest(rr)!=reread["payload_sha256"]:raise ValueError("READBACK")
    state=p.unpack(reread["tree"],rr)
    if not all(torch.equal(v,state[k]) for k,v in module.state_dict().items()):raise ValueError("MODULE_READBACK")
    return m["sha256"]



from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE,contract_identity
from janus_model.train_registry import batch_from,tokens
WIDTH=64
BATCH=16
STEPS=320
SEEDS=(1337,2903)
CELLS=("known_known","novel_known","known_novel","novel_novel")
ARMS=("baseline","template_aug","numeric_aux","both")
# Each template contains left operand, relation, right operand in that order.
FORMS=(
 (("Q:Is "," greater than ","? Y/N:\nJANUS:"),("Q:Is "," less than ","? Y/N:\nJANUS:")),
 (("Q:Compare "," > ","? Y/N:\nJANUS:"),("Q:Compare "," < ","? Y/N:\nJANUS:")),
 (("Q:Does "," exceed ","? Y/N:\nJANUS:"),("Q:Does "," fall below ","? Y/N:\nJANUS:")),
 (("Q:Would "," be larger than ","? Y/N:\nJANUS:"),("Q:Would "," be smaller than ","? Y/N:\nJANUS:")),
 (("Q:True or false: "," is above ","? Y/N:\nJANUS:"),("Q:True or false: "," is below ","? Y/N:\nJANUS:")),
 (("Q:Check if "," is bigger than ","? Y/N:\nJANUS:"),("Q:Check if "," is smaller than ","? Y/N:\nJANUS:")),
 (("Q:Tell me whether "," surpasses ","? Y/N:\nJANUS:"),("Q:Tell me whether "," trails ","? Y/N:\nJANUS:")),
 (("Q:Verify "," is greater than ","? Y/N:\nJANUS:"),("Q:Verify "," is less than ","? Y/N:\nJANUS:")))
def render(x,y,op,form):
    f=FORMS[form][op];ids=[256];roles=[0]
    for text,r in ((f[0],0),(str(x),1),(f[1],3),(str(y),2),(f[2],0)):
        b=list(text.encode("ascii"));ids+=b;roles += [r]*len(b)
    n=len(ids)
    if n>WIDTH:raise ValueError("WIDTH")
    return ids+[0]*(WIDTH-n),roles+[0]*(WIDTH-n),[True]*n+[False]*(WIDTH-n)
def pairs(lo,hi,n,seed,seen):
    rng=random.Random(seed);out=[]
    while len(out)<n:
        a,b=sorted(rng.sample(range(lo,hi+1),2))
        if (a,b) not in seen:seen.add((a,b));out.append((a,b))
    return out
def render_set(ps,forms,seed):
    rng=random.Random(seed);rows=[]
    for a,b in ps:
        f=rng.choice(forms)
        for op in (0,1):
            for order in (0,1):
                x,y=(a,b) if order==0 else (b,a);ids,roles,m=render(x,y,op,f)
                rows.append((ids,roles,m,op,int(x>y) if op==0 else int(x<y),[x/1000.,y/1000.]))
    return tuple(torch.tensor([r[i] for r in rows]) for i in range(6))
def dataset():
    seen=set();tr=pairs(10,399,384,1811,seen);dk=pairs(10,399,64,1812,seen);dn=pairs(400,699,64,1813,seen);tk=pairs(10,399,96,1814,seen);tn=pairs(700,999,96,1815,seen)
    def cells(k,n,f,seed):return {s:render_set(ps,forms,seed) for s,ps,forms in zip(CELLS,(k,n,k,n),((0,1,2),(0,1,2),(f,),(f,)))}
    train={False:render_set(tr,(0,1,2),1833),True:render_set(tr,(0,1,2,5,6,7),1833)}
    dev=cells(dk,dn,3,1844);test=cells(tk,tn,4,1855)
    def keys(d):return {tuple(x.tolist()) for x in d[0]}
    a=keys(train[False])|keys(train[True]);b=set().union(*(keys(d) for d in dev.values()));c=set().union(*(keys(d) for d in test.values()))
    if a&b or a&c or b&c:raise ValueError("LEAK")
    return train,dev,test
class Factor(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(258,32);self.context=nn.GRU(32,48,batch_first=True,bidirectional=True)
        self.tags=nn.Linear(96,4);self.digit=nn.Embedding(10,16)
        self.numeric=nn.Sequential(nn.Linear(64,48),nn.GELU(),nn.Linear(48,16));self.value=nn.Linear(16,1)
        self.rel=nn.Linear(96,2);self.decision=nn.Sequential(nn.Linear(16*2+96+2,96),nn.GELU(),nn.Linear(96,2))
    def encode(self,ids,mask):
        h,_=self.context(self.emb(ids)*mask.unsqueeze(-1));tag=self.tags(h);w=tag.softmax(-1)*mask.unsqueeze(-1)
        # Engineered digit alphabet and right-aligned soft positional pooling.
        # No integer parsing, numeric comparison or truth label in inference.
        digit=((ids>=48)&(ids<=57)&mask).float()
        dw=w[...,1:3]*digit.unsqueeze(-1)
        pos=torch.flip(torch.cumsum(torch.flip(dw,[1]),1),[1])-dw
        basis=(1-(pos.unsqueeze(-1)-torch.arange(4)[None,None,None,:]).abs()).clamp_min(0)
        ww=basis*dw.unsqueeze(-1);e=self.digit((ids-48).clamp(0,9))
        v=torch.einsum("btrk,btd->brkd",ww,e).flatten(2)
        num=self.numeric(v);values=self.value(num).squeeze(-1)
        relslot=(h*w[...,3:4]).sum(1)/w[...,3].sum(1,keepdim=True).clamp_min(1e-6)
        return num,relslot,tag,self.rel(relslot),values
    def decide(self,num,rel):
        # Value projection is included in every arm; numeric labels only in aux arms.
        return self.decision(torch.cat([num.flatten(1),rel,self.value(num).squeeze(-1)],-1))
    def forward(self,ids,mask):
        num,rel,tag,op,value=self.encode(ids,mask)
        return self.decide(num,rel),tag,op,value
def subset(d,idx):return tuple(v[idx] for v in d)
@torch.no_grad()
def evaluate(mod,d,patch=False):
    mod.eval();pred=[];labels=[];ops=[];op_pred=[];role_correct=[0]*4;role_total=[0]*4;err=0.;patched={"swap":0,"relation":0,"sham":0,"same_label":0};orig_correct=0;patch_n=0
    for i in range(0,len(d[0]),BATCH):
        ids,r,m,op,y,value=subset(d,slice(i,i+BATCH));num,rel,tag,relout,val=mod.encode(ids,m);q=mod.decide(num,rel);pr=q.argmax(-1)
        pred+=pr.tolist();labels+=y.tolist();ops+=op.tolist();op_pred+=relout.argmax(-1).tolist();err+=float((val-value).abs().sum())
        tp=tag.argmax(-1)
        for k in range(4):
            role_total[k]+=int(((r==k)&m).sum());role_correct[k]+=int(((tp==k)&(r==k)&m).sum())
        if patch:
            # Fixed interventions on paired slots: opposite operand order,
            # opposite relation from same numeric pair, sham and same-label donor.
            # Report conditional effects on originally correct responses.
            good=pr==y;orig_correct+=int(good.sum());patch_n+=len(y)
            rel_idx=torch.arange(len(y))^2
            donor_idx=(torch.arange(len(y))+4)%len(y)
            for k,qq in (("swap",mod.decide(num[:,[1,0]],rel)),("relation",mod.decide(num,rel[rel_idx])),("sham",mod.decide(num.clone(),rel.clone())),("same_label",mod.decide(num[donor_idx],rel))):
                patched[k]+=int(((qq.argmax(-1)!=pr)&good).sum())
    ok=[p==y for p,y in zip(pred,labels)];n=len(ok)
    return {"n":n,"correct":sum(ok),"by_label":[sum(v and y==k for v,y in zip(ok,labels)) for k in (0,1)],"all_four_correct":sum(all(ok[i:i+4]) for i in range(0,n,4)),"quartets":n//4,"both_swap_correct":sum(ok[i] and ok[i+1] for i in range(0,n,2)),"pairs":n//2,"relation_correct":sum(a==b for a,b in zip(ops,op_pred)),"role_correct":role_correct,"role_total":role_total,"numeric_mae":err/(2*n),"predicted":pred,"expected":labels,"patch":{"original_correct":orig_correct,"n":patch_n,"flips":patched} if patch else None}
def compact(r):return {k:v for k,v in r.items() if k not in ("predicted","expected")}
def qualify(r):return r["correct"]>=math.ceil(.75*r["n"]) and min(r["by_label"])>=math.ceil(.30*r["n"]) and r["both_swap_correct"]>=math.ceil(.60*r["pairs"])
def train(tr,dev,test,seed,arm,folder):
    torch.manual_seed(seed);mod=Factor();opt=torch.optim.AdamW(mod.parameters(),lr=.002);g=torch.Generator().manual_seed(seed)
    data=tr[arm in ("template_aug","both")];aux=arm in ("numeric_aux","both");history=[];losses=[];save_module(mod,folder/"initial",arm)
    for step in range(1,STEPS+1):
        j=torch.randint(len(data[0])//4,(BATCH//4,),generator=g);idx=(4*j[:,None]+torch.arange(4)[None,:]).flatten()
        ids,r,m,op,y,value=subset(data,idx);mod.train();opt.zero_grad(set_to_none=True);q,tg,rel,val=mod(ids,m)
        margin=q[:,1]-q[:,0];contrast=F.softplus(-(margin[1::2]-margin[0::2])*(2*y[1::2]-1)).mean()
        loss=F.cross_entropy(q,y)+.25*contrast+.3*F.cross_entropy(rel,op)+.5*F.cross_entropy(tg[m],r[m],weight=torch.tensor([.2,1.,1.,1.]))+float(aux)*4*F.mse_loss(val,value)
        loss.backward();torch.nn.utils.clip_grad_norm_(mod.parameters(),1.);opt.step();losses.append(float(loss.item()))
        if step%80==0:history.append({"step":step,"dev":{k:compact(evaluate(mod,d)) for k,d in dev.items()},"manifest":save_module(mod,folder/f"step-{step}",arm)})
    forecast={"qualified":all(qualify(v) for v in history[-1]["dev"].values()),"method":"DEV_ONLY_UNCHANGED_GATE"}
    l.write(folder/"forecast.json",t.seal(forecast));result={k:evaluate(mod,d,True) for k,d in test.items()}
    qualified=forecast["qualified"] and all(qualify(v) for v in result.values())
    report={"seed":seed,"arm":arm,"parameters":sum(x.numel() for x in mod.parameters()),"updates":STEPS,"history":history,"forecast":forecast,"test":result,"qualified":qualified,"losses":losses}
    l.write(folder/"report.json",t.seal(report));return report
@torch.no_grad()
def guard(base,original):
    contract=contract_identity();g=torch.Generator().manual_seed(contract["anchor"]["seed"]);stream=tokens(DEFAULT_ANCHOR);exact=0
    for _ in range(EVAL_BATCHES):
        x,y=batch_from(stream,EVAL_BATCH_SIZE,base.config.context_length,g);z,loss=base(x,y);zz,ll=base(x,y);exact+=int(torch.equal(z,zz) and torch.equal(loss,ll))
    core=sum(torch.equal(v,base.state_dict()[k]) for k,v in original.items())
    if core!=len(original) or exact!=EVAL_BATCHES:raise ValueError("PROTECTION")
    return {"core_exact":core,"core_count":len(original),"anchor_exact":exact,"anchor_count":EVAL_BATCHES,"scope":"FROZEN_CORE_ONLY_NO_ACTIVATION"}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    c.configure();base,source=recall(a.archive);base.eval();base.requires_grad_(False);before={k:v.clone() for k,v in base.state_dict().items()}
    tr,dev,test=dataset();reports=[]
    for seed in SEEDS:
        for arm in ARMS:reports.append(train(tr,dev,test,seed,arm,a.out/str(seed)/arm))
    groups=[]
    for arm in ARMS:
        rr=[r for r in reports if r["arm"]==arm]
        groups.append({"arm":arm,"parameters":rr[0]["parameters"],"qualified":sum(r["qualified"] for r in rr),"test":{k:{n:sum(r["test"][k][n] for r in rr) for n in ("correct","n","both_swap_correct","pairs","all_four_correct","quartets","relation_correct")} for k in CELLS},"per_seed":[{"seed":r["seed"],"forecast":r["forecast"],"qualified":r["qualified"],"test":{k:compact(v) for k,v in r["test"].items()}} for r in rr]})
    qualified=[r["arm"] for r in groups if r["qualified"]==len(SEEDS)]
    report=t.seal({"schema":"janus.temporal.relational.invariance.exam.v1","source":source,"groups":groups,"total_updates":len(reports)*STEPS,"protection":guard(base,before),"qualified_arms":qualified,"gate":"RESEARCH_CANDIDATES" if qualified else "HOLD","promotion_authority":False,"limitations":["Separate byte branch; native weights frozen and not used as features","Digit alphabet and right-aligned soft positions are engineered inductive biases, not discovered arithmetic","Numeric auxiliary ground truth only in training; no integer parsing or comparison at inference","Factorial template diversity and numeric auxiliary within new architecture; R1.7 comparison historical, not matched architecture","Slot interventions fixed before test but not full causal proof; report conditional flips and same-label/sham controls, no independent confirmatory sample","No active native routing, transfer, or general language claim"]})
    l.write(a.out/"exam.json",report);print("RELATIONAL_INVARIANCE="+t.canonical(report).decode(),flush=True)
if __name__=="__main__":main()
