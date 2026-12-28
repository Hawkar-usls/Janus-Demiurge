"""R1.7 object/relationship factorization: matched-budget supervised diagnostic.
No arithmetic solver in inference. Oracle roles are a diagnostic, never admission.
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

WIDTH=64
BATCH=16
STEPS=320
SEEDS=(1337,2903)
ARMS=("direct","learned","oracle","shuffled_oracle")
CELLS=("known_known","novel_known","known_novel","novel_novel")
# Every format provides token-role labels only through rendering, not an answer.
# 0 background; 1 left operand; 2 right operand; 3 relation phrase.
FORMS=[
 ("Q:Is ",""," greater than ","","? Y/N:\nJANUS:"),
 ("Q:Compare ",""," > ","","? Y/N:\nJANUS:"),
 ("Q:Does ",""," exceed ","","? Y/N:\nJANUS:"),
 ("Q:Would ",""," be larger than ","","? Y/N:\nJANUS:"),
 ("Q:True or false: ",""," is above ","","? Y/N:\nJANUS:"),
 ("Q:Is ",""," less than ","","? Y/N:\nJANUS:"),
 ("Q:Compare ",""," < ","","? Y/N:\nJANUS:"),
 ("Q:Does ",""," fall below ","","? Y/N:\nJANUS:"),
 ("Q:Would ",""," be smaller than ","","? Y/N:\nJANUS:"),
 ("Q:True or false: ",""," is below ","","? Y/N:\nJANUS:")
]
def render(x,y,op,form):
    f=FORMS[form+5*op]
    pieces=[(f[0],0),(str(x),1),(f[2],3),(str(y),2),(f[4],0)]
    ids=[256];roles=[0]
    for text,r in pieces:
        raw=list(text.encode("ascii"));ids+=raw;roles += [r]*len(raw)
    if len(ids)>WIDTH:raise ValueError("WIDTH")
    n=len(ids);ids += [0]*(WIDTH-n);roles += [0]*(WIDTH-n)
    return ids,roles,[True]*n+[False]*(WIDTH-n)
def pairs(lo,hi,n,seed,used):
    rng=random.Random(seed);out=[]
    while len(out)<n:
        a,b=sorted(rng.sample(range(lo,hi+1),2))
        if (a,b) in used:continue
        used.add((a,b));out.append((a,b))
    return out
def render_set(ps,forms,seed):
    rng=random.Random(seed);rows=[]
    for pi,(a,b) in enumerate(ps):
        form=rng.choice(forms)
        # Four matched statements per numeric pair, two operators, two orders.
        for op in (0,1):
            for order in (0,1):
                x,y=(a,b) if order==0 else (b,a)
                ids,r,m=render(x,y,op,form)
                truth=int(x>y) if op==0 else int(x<y)
                rows.append((ids,r,m,op,truth,pi))
    return tuple(torch.tensor([row[i] for row in rows]) for i in range(6))
def dataset():
    seen=set();tr=pairs(10,399,384,11,seen)
    dk=pairs(10,399,64,12,seen);dn=pairs(400,699,64,13,seen)
    tk=pairs(10,399,96,14,seen);tn=pairs(700,999,96,15,seen)
    def cells(k,n,f,seed):return {s:render_set(ps,forms,seed) for s,ps,forms in zip(CELLS,(k,n,k,n),((0,1,2),(0,1,2),(f,),(f,)))}
    train=render_set(tr,(0,1,2),33);dev=cells(dk,dn,3,44);test=cells(tk,tn,4,55)
    def keys(d):return {tuple(x.tolist()) for x in d[0]}
    a=keys(train);b=set().union(*(keys(d) for d in dev.values()));c=set().union(*(keys(d) for d in test.values()))
    if a&b or a&c or b&c:raise ValueError("LEAK")
    return train,dev,test
class Factor(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(258,32);self.pos=nn.Embedding(WIDTH,16)
        self.seq=nn.GRU(48,48,batch_first=True,bidirectional=True)
        self.tags=nn.Linear(96,4);self.rel=nn.Linear(96,2)
        self.decision=nn.Sequential(nn.Linear(96*3,96),nn.GELU(),nn.Linear(96,2))
    def forward(self,ids,roles,mask,arm,shuffle=None,intervene=False):
        x=torch.cat([self.emb(ids),self.pos(torch.arange(WIDTH))[None,:,:].expand(len(ids),-1,-1)],-1)*mask.unsqueeze(-1)
        h,_=self.seq(x);tag=self.tags(h)
        if arm=="learned":w=tag.softmax(-1)[...,1:]
        elif arm in ("oracle","shuffled_oracle"):
            w=F.one_hot(roles,4).float()[...,1:]
            if arm=="shuffled_oracle":
                if shuffle is None:raise ValueError("SHUFFLE")
                w=torch.where(shuffle[:,None,None],w[:,:,[1,0,2]],w)
        else:
            # All heads see the same global representation; no role labels.
            w=torch.ones_like(tag[...,1:])
        w=w*mask.unsqueeze(-1)
        slots=torch.einsum("btr,bth->brh",w,h)/w.sum(1).clamp_min(1e-6).unsqueeze(-1)
        rel=self.rel(slots[:,2])
        if intervene:slots=slots[:,[1,0,2]]
        return self.decision(slots.flatten(1)),tag,rel
def subset(data,idx):return tuple(v[idx] for v in data)
def eval_model(mod,data,arm,seed,intervene=False):
    mod.eval();pred=[];labels=[];ops=[];op_pred=[];tags=0;tag_total=0;role_correct=[0]*4;role_total=[0]*4
    g=torch.Generator().manual_seed(seed+810)
    with torch.no_grad():
        for i in range(0,len(data[0]),BATCH):
            ids,r,m,op,y,_=subset(data,slice(i,i+BATCH))
            sh=torch.rand(len(y),generator=g)<.5
            q,tg,rel=mod(ids,r,m,arm,sh,intervene);pred+=q.argmax(-1).tolist();labels+=y.tolist();ops+=op.tolist();op_pred+=rel.argmax(-1).tolist()
            tp=tg.argmax(-1)
            for k in range(4):
                role_total[k]+=int(((r==k)&m).sum());role_correct[k]+=int(((tp==k)&(r==k)&m).sum())
    ok=[p==y for p,y in zip(pred,labels)];n=len(ok)
    return {"n":n,"correct":sum(ok),"by_label":[sum(v and y==k for v,y in zip(ok,labels)) for k in (0,1)],"all_four_correct":sum(all(ok[i:i+4]) for i in range(0,n,4)),"quartets":n//4,"both_swap_correct":sum(ok[i] and ok[i+1] for i in range(0,n,2)),"pairs":n//2,"relation_correct":sum(a==b for a,b in zip(ops,op_pred)),"role_correct":role_correct,"role_total":role_total,"predicted":pred,"expected":labels}
def compact(r):return {k:v for k,v in r.items() if k not in ("predicted","expected")}
def qualify(r):return r["correct"]>=math.ceil(.75*r["n"]) and min(r["by_label"])>=math.ceil(.30*r["n"]) and r["both_swap_correct"]>=math.ceil(.60*r["pairs"])
def train(data,dev,test,seed,arm,folder):
    torch.manual_seed(seed);mod=Factor();opt=torch.optim.AdamW(mod.parameters(),lr=.0015);g=torch.Generator().manual_seed(seed);sg=torch.Generator().manual_seed(seed+992)
    hist=[];losses=[];save_module(mod,folder/"initial",arm)
    for step in range(1,STEPS+1):
        j=torch.randint(len(data[0])//4,(BATCH//4,),generator=g)
        idx=(4*j[:,None]+torch.arange(4)[None,:]).flatten()
        ids,r,m,op,y,_=subset(data,idx);sh=torch.rand(len(y),generator=sg)<.5
        mod.train();opt.zero_grad(set_to_none=True);q,tg,rel=mod(ids,r,m,arm,sh)
        truth=F.cross_entropy(q,y)
        # Opposite truth margins for swapped arguments, same relation.
        margin=q[:,1]-q[:,0];contrast=F.softplus(-(margin[1::2]-margin[0::2])*(2*y[1::2]-1)).mean()
        tag_loss=F.cross_entropy(tg[m],r[m],weight=torch.tensor([.2,1.,1.,1.]))
        rel_loss=F.cross_entropy(rel,op)
        loss=truth+.25*contrast+.3*rel_loss+(.5 if arm=="learned" else 0.)*tag_loss
        loss.backward();torch.nn.utils.clip_grad_norm_(mod.parameters(),1.);opt.step();losses.append(float(loss.item()))
        if step%80==0:hist.append({"step":step,"dev":{k:compact(eval_model(mod,v,arm,seed)) for k,v in dev.items()},"manifest":save_module(mod,folder/f"step-{step}",arm)})
    pred={"qualified":all(qualify(v) for v in hist[-1]["dev"].values()),"method":"PRE_TEST_DEV_GATE"}
    l.write(folder/"forecast.json",t.seal(pred))
    result={k:eval_model(mod,v,arm,seed) for k,v in test.items()}
    # Diagnostic slot swapping (not an independently validated causal finding).
    swapped={k:eval_model(mod,v,arm,seed,True) for k,v in test.items()}
    effects={k:{"original_correct":v["correct"],"swapped_correct":swapped[k]["correct"],"swap_prediction_flip":sum(a!=b for a,b in zip(v["predicted"],swapped[k]["predicted"])),"n":v["n"]} for k,v in result.items()}
    r={"seed":seed,"arm":arm,"parameters":sum(v.numel() for v in mod.parameters()),"updates":STEPS,"history":hist,"forecast":pred,"test":result,"slot_intervention":effects,"qualified":pred["qualified"] and all(qualify(v) for v in result.values()),"losses":losses}
    l.write(folder/"report.json",t.seal(r));return r
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    c.configure();base,source=recall(a.archive);base.requires_grad_(False);base.eval();before={k:v.clone() for k,v in base.state_dict().items()}
    train_data,dev,test=dataset();reports=[]
    for seed in SEEDS:
        for arm in ARMS:reports.append(train(train_data,dev,test,seed,arm,a.out/str(seed)/arm))
    exact=sum(torch.equal(v,base.state_dict()[k]) for k,v in before.items())
    if exact!=len(before):raise ValueError("CORE")
    groups=[]
    for arm in ARMS:
        rr=[r for r in reports if r["arm"]==arm]
        groups.append({"arm":arm,"parameters":rr[0]["parameters"],"qualified":sum(r["qualified"] for r in rr),"test":{k:{name:sum(r["test"][k][name] for r in rr) for name in ("correct","n","both_swap_correct","pairs","all_four_correct","quartets","relation_correct")} for k in CELLS},"per_seed":[{"seed":r["seed"],"forecast":r["forecast"],"qualified":r["qualified"],"test":{k:compact(v) for k,v in r["test"].items()},"slot_intervention":r["slot_intervention"]} for r in rr]})
    learned=next(r for r in groups if r["arm"]=="learned")
    report=t.seal({"schema":"janus.temporal.semantic.factorization.exam.v1","source":source,"groups":groups,"total_updates":len(reports)*STEPS,"core_exact":exact,"core_count":len(before),"gate":"RESEARCH_CANDIDATE" if learned["qualified"]==len(SEEDS) else "HOLD","promotion_authority":False,"limitations":["Separate trainable byte GRU branch; historical native weights recovered but not used as features in this diagnostic","Oracle roles are supplied from generator; shuffled oracle randomly swaps argument roles; never eligible for admission","Learned role supervision changes loss, direct baseline shares architecture but tag loss zero; not a pure architecture-only ablation","Controlled English comparison > and < only, parity deferred","Slot swap is exploratory, not preregistered confirmatory causal activation patching","No active native routing, transfer or broad language claims"]})
    l.write(a.out/"exam.json",report);print("SEMANTIC_FACTORIZATION="+t.canonical(report).decode(),flush=True)
if __name__=="__main__":main()
