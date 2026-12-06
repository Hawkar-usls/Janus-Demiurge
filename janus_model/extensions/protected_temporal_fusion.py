"""R1.4 protected temporal fusion. R1.3 recall and dataset reused verbatim except budget.
Frozen core, scoped residual adapters, conservative dev-only routing, no native admission.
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
def rows(split):
    # Distinct numeric ranges and held-out wording; tasks deliberately narrow.
    lo,n={"train":(10,48),"dev":(100,16),"test":(200,32)}[split]
    result={}
    for skill in ("comparison","parity"):
        r=[]
        for i in range(n):
            x=lo+i; delta=1+(i//4)%7; y=x+delta if i%4>=2 else x-delta
            if skill=="comparison":
                prompt={"train":f"Q:{x}>{y}? Y or N:\nJANUS:","dev":f"Q:Is {x}>{y}? Y/N:\nJANUS:","test":f"Q:Greater: {x} > {y}? Y/N:\nJANUS:"}[split]; ans="Y" if x>y else "N"
            else:
                prompt={"train":f"Q:{x} even? Y or N:\nJANUS:","dev":f"Q:Is {x} even? Y/N:\nJANUS:","test":f"Q:Even number {x}? Y/N:\nJANUS:"}[split];ans="Y" if x%2==0 else "N"
            r.append({"prompt":prompt,"answer":ans,"skill":skill})
        result[skill]=r
    return result
def batch(rows,model):
    seq=[ByteTokenizer.encode(r["prompt"],bos=True) for r in rows]
    if max(map(len,seq))>model.config.context_length:raise ValueError("CONTEXT")
    # Right padding does not affect earlier causal positions.
    width=64
    if max(map(len,seq))>width or width>model.config.context_length:raise ValueError("WIDTH")
    x=torch.tensor([s+[0]*(width-len(s)) for s in seq]);pos=torch.tensor([len(s)-1 for s in seq]);y=torch.tensor([ord(r["answer"]) for r in rows])
    return x,pos,y
def logits(model,x,pos):
    z,_=model(x);return z[torch.arange(len(x)),pos]
@torch.no_grad()
def evaluate(model,data):
    model.eval();out={}
    for skill,rs in data.items():
        results=[];loss=0.
        for i in range(0,len(rs),BATCH):
            r=rs[i:i+BATCH];x,pos,y=batch(r,model);z=logits(model,x,pos);pred=z.argmax(-1)
            loss+=F.cross_entropy(z,y,reduction="sum").item()
            results.extend({"prompt":v["prompt"],"expected":v["answer"],"predicted_byte":int(q),"correct":int(q)==ord(v["answer"])} for v,q in zip(r,pred))
        out[skill]={"correct":sum(r["correct"] for r in results),"n":len(rs),"nll":loss/len(rs),"rows":results}
    return out
@torch.no_grad()
def anchor(model):
    model.eval();strings=["JANUS records evidence before making a claim.","A hypothesis is not an observation.","The system preserves failed experiments.","Memory must preserve the source of an observation."]
    losses=[]
    for s in strings:
        v=torch.tensor([ByteTokenizer.encode(s,bos=True,eos=True)]);_,loss=model(v[:,:-1],v[:,1:]);losses.append(loss.item())
    return sum(losses)/len(losses)
def schedule(data,seed):
    rng=random.Random(seed);a=data["comparison"];b=data["parity"]
    return [[rng.choice(a) for _ in range(BATCH)] for _ in range(STEPS)],[[rng.choice(b) for _ in range(BATCH)] for _ in range(STEPS)],[[rng.choice(a) for _ in range(BATCH//2)]+[rng.choice(b) for _ in range(BATCH//2)] for _ in range(STEPS)]


import re
import torch.nn as nn
from janus_model.eval_contract import DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE,contract_identity
from janus_model.train_registry import batch_from,tokens
RANK=64
SKILLS=("comparison","parity")
PATTERNS={
 "comparison": re.compile(r"Q:(?:[0-9]{1,6}>[0-9]{1,6}\? Y or N:|Is [0-9]{1,6}>[0-9]{1,6}\? Y/N:|Greater: [0-9]{1,6} > [0-9]{1,6}\? Y/N:)\nJANUS:"),
 "parity": re.compile(r"Q:(?:[0-9]{1,6} even\? Y or N:|Is [0-9]{1,6} even\? Y/N:|Even number [0-9]{1,6}\? Y/N:)\nJANUS:")
}
def scope(prompt):
    return next((k for k,v in PATTERNS.items() if v.fullmatch(prompt)),None)
class Adapter(nn.Module):
    def __init__(self):
        super().__init__();self.down=nn.Linear(258,RANK);self.up=nn.Linear(RANK,258)
        nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
    def forward(self,z):return z+self.up(torch.tanh(self.down(z)))
def clone(a):return copy.deepcopy(a)
def make(seed):
    torch.manual_seed(seed);return Adapter()
def get_base(base,rs):
    x,pos,y=batch(rs,base)
    with torch.no_grad():z=logits(base,x,pos)
    return z,y
def train_adapter(base,student,groups,teacher,seed,exchange,allow_transfer=False):
    torch.manual_seed(seed);student.train();teacher.eval()
    opt=torch.optim.AdamW(student.parameters(),lr=.002);losses=[];transferred=0
    for rs in groups:
        z,y=get_base(base,rs);opt.zero_grad(set_to_none=True)
        s=student(z)
        with torch.no_grad():q=teacher(z)
        # Soft targets only on matching, correct teacher predictions, not whole model.
        mask=torch.tensor([r["skill"]=="parity" for r in rs]) & (q.argmax(-1)==y)
        kl=F.kl_div(F.log_softmax(s/2,dim=-1),F.softmax(q/2,dim=-1),reduction="none").sum(-1)*4
        loss=F.cross_entropy(s,y)+.5*(kl*mask.float()).sum()/len(rs)*float(exchange and allow_transfer)
        if exchange and allow_transfer:transferred+=int(mask.sum())
        loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),1.);opt.step();losses.append(float(loss.item()))
    return losses,transferred
@torch.no_grad()
def eval_adapter(base,adapter,data):
    adapter.eval();out={}
    for skill,rs in data.items():
        results=[];loss=0.
        for i in range(0,len(rs),BATCH):
            r=rs[i:i+BATCH];z,y=get_base(base,r);z=adapter(z);pred=z.argmax(-1)
            loss+=F.cross_entropy(z,y,reduction="sum").item()
            results.extend({"prompt":v["prompt"],"expected":v["answer"],"predicted_byte":int(q),"correct":int(q)==ord(v["answer"])} for v,q in zip(r,pred))
        out[skill]={"correct":sum(r["correct"] for r in results),"n":len(rs),"nll":loss/len(rs),"rows":results}
    return out
def lost(b,a):return sum(x["correct"] and not y["correct"] for x,y in zip(b["rows"],a["rows"]))
def calibration(base_dev,adapt_dev):
    return {k:adapt_dev[k]["correct"]>base_dev[k]["correct"] and lost(base_dev[k],adapt_dev[k])==0 and adapt_dev[k]["nll"]<base_dev[k]["nll"] for k in SKILLS}
@torch.no_grad()
def routed(base,adapter,prompt,enabled):
    ids=torch.tensor([ByteTokenizer.encode(prompt,bos=True)])
    z,_=base(ids)
    # Exact full-prompt grammar, reject truncation. Only the first response byte
    # can be modified; no arbitrary continuation or unrecognized text.
    k=scope(prompt)
    if ids.shape[1]<=base.config.context_length and enabled.get(k,False):
        z=z.clone();z[:,-1,:]=adapter(z[:,-1,:])
    return z
@torch.no_grad()
def routed_eval(base,adapter,data,enabled):
    out={}
    for k,rs in data.items():
        scores=[];loss=0.
        for r in rs:
            z=routed(base,adapter,r["prompt"],enabled)[:,-1,:]
            target=torch.tensor([ord(r["answer"])]);loss+=F.cross_entropy(z,target).item()
            q=int(z.argmax(-1).item());scores.append({"prompt":r["prompt"],"expected":r["answer"],"predicted_byte":q,"correct":q==int(target.item())})
        out[k]={"correct":sum(x["correct"] for x in scores),"n":len(rs),"nll":loss/len(rs),"rows":scores}
    return out
@torch.no_grad()
def protected(base,adapter,enabled):
    # Actual frozen anchor contract and outside-scope adversarial prompts.
    contract=contract_identity();g=torch.Generator().manual_seed(contract["anchor"]["seed"]);stream=tokens(DEFAULT_ANCHOR)
    old=[];new=[];exact=0
    for _ in range(EVAL_BATCHES):
        x,y=batch_from(stream,EVAL_BATCH_SIZE,base.config.context_length,g)
        z,loss=base(x,y)
        # The native corpus path is not a scoped prompt. Assert routing is
        # never invoked on decoded ordinary corpus rows, and compare actual logits.
        for row in x:
            if scope(ByteTokenizer.decode(row.tolist())) is not None:raise ValueError("ANCHOR_SCOPE_COLLISION")
        zz,ll=base(x,y);old.append(loss.item());new.append(ll.item())
        exact+=int(torch.equal(z,zz) and torch.equal(loss,ll))
    prompts=["JANUS records evidence.","Привет, Янус.","Explain whether 12 is even.","Q:12 even? Y or N:\nJANUS: because","Q:12 even? Y or N:\nJANUS:\n","Q:9999999 even? Y or N:\nJANUS:","Please answer Q:12 even? Y or N:\nJANUS:","Q:12>11? Y or N:\nJANUS: Y","Q:12 even? Y or N:\nJANUS:\u200b","x"*200]
    prompts += [f"Describe observation {i} and preserve uncertainty." for i in range(22)]
    same=0
    for q in prompts:
        ids=torch.tensor([ByteTokenizer.encode(q,bos=True)])
        direct,_=base(ids);out=routed(base,adapter,q,enabled)
        same+=int(torch.equal(direct,out))
    return {"anchor_batches_exact":exact,"anchor_batches":EVAL_BATCHES,"anchor_nll":sum(new)/len(new),"anchor_baseline_nll":sum(old)/len(old),"outside_exact":same,"outside_count":len(prompts),"anchor_sha256":contract["anchor"]["sha256"]}
def save_adapter(a,folder):
    folder.mkdir(parents=True,exist_ok=True)
    tree,raw=p.pack(dict(a.state_dict()))
    m=p.seal({"schema":"janus.temporal.protected.adapter.v1","source_manifest":MANIFEST,"rank":RANK,"tree":tree,"payload_sha256":p.digest(raw),"payload_bytes":len(raw),"activation_authority":False})
    p.save(folder/"genome.json",p.canonical(m)+b"\n");p.save(folder/"tensors.bin",raw)
    q=p.unpack(m["tree"],p.read(folder/"tensors.bin"));b=make(0);b.load_state_dict(q,strict=True)
    if not all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()):raise ValueError("ADAPTER_READBACK")
    return m["sha256"]
def count(r):return sum(v["correct"] for v in r.values())
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    c.configure();base,source=recall(a.archive);base.eval();base.requires_grad_(False)
    before={k:v.detach().clone() for k,v in base.state_dict().items()}
    train_data,dev,test=[rows(k) for k in ("train","dev","test")]
    sets=[{r["prompt"] for rs in d.values() for r in rs} for d in (train_data,dev,test)]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i+1,3)):raise ValueError("DATA_LEAK")
    if any(scope(r["prompt"])!=k for d in (train_data,dev,test) for k,rs in d.items() for r in rs):raise ValueError("ROUTER_COVERAGE")
    zero=make(0);bd=routed_eval(base,zero,dev,{});bt=routed_eval(base,zero,test,{})
    reports=[]
    for seed in SEEDS:
        groups=schedule(train_data,seed)
        for mode in MODES:
            start=time.monotonic();receiver=make(seed);teacher=make(seed)
            la,_=train_adapter(base,receiver,groups[0],clone(receiver),seed+1,False)
            if mode=="sequential":
                lb,_=train_adapter(base,receiver,groups[1],clone(receiver),seed+2,False);teacher=clone(receiver)
            else:lb,_=train_adapter(base,teacher,groups[1],clone(teacher),seed+2,False)
            pre=eval_adapter(base,receiver,dev);td=eval_adapter(base,teacher,dev)
            allow=td["parity"]["correct"]>pre["parity"]["correct"] and lost(pre["parity"],td["parity"])==0 and td["parity"]["nll"]<pre["parity"]["nll"]
            forecast={"method":"DEV_ONLY_CONSERVATIVE_TRANSFER_GATE","allow":allow,"teacher_parity_correct":td["parity"]["correct"],"receiver_parity_correct":pre["parity"]["correct"],"teacher_parity_nll":td["parity"]["nll"],"receiver_parity_nll":pre["parity"]["nll"]}
            folder=a.out/str(seed)/mode;folder.mkdir(parents=True,exist_ok=True);l.write(folder/"forecast.json",t.seal(forecast))
            teacher_id=save_adapter(teacher,folder/"teacher");pre_id=save_adapter(receiver,folder/"pre_fusion")
            lc,transferred=train_adapter(base,receiver,groups[2],teacher,seed+3,mode=="fusion",allow)
            # Routing is calibrated through the same actual single-prompt path as test.
            ad=routed_eval(base,receiver,dev,{k:True for k in SKILLS});enabled=calibration(bd,ad)
            raw_test=routed_eval(base,receiver,test,{k:True for k in SKILLS});result=routed_eval(base,receiver,test,enabled)
            protection=protected(base,receiver,enabled)
            exact=sum(torch.equal(v,base.state_dict()[k]) for k,v in before.items())
            if exact!=len(before):raise ValueError("CORE_MUTATED")
            lost_count=sum(lost(bt[k],result[k]) for k in SKILLS)
            report={"seed":seed,"mode":mode,"updates":3*STEPS,"training_examples":3*STEPS*BATCH,"teacher_forward_examples":3*STEPS*BATCH,"adapter_parameters":sum(v.numel() for v in receiver.parameters()),"forecast":forecast,"transferred_examples":transferred,"enabled":enabled,"raw_test":raw_test,"routed_test":result,"correct":count(result),"lost_baseline_correct":lost_count,"protection":protection,"core_exact":exact,"core_tensors":len(before),"teacher_manifest":teacher_id,"pre_manifest":pre_id,"final_manifest":save_adapter(receiver,folder/"final"),"losses":la+lb+lc,"wall_seconds":time.monotonic()-start}
            l.write(folder/"report.json",t.seal(report));reports.append(report)
    paired=[]
    for seed in SEEDS:
        d={r["mode"]:r for r in reports if r["seed"]==seed};f=d["fusion"];s=d["sequential"];q=d["parallel_control"]
        protected_ok=f["lost_baseline_correct"]==0 and f["protection"]["anchor_batches_exact"]==EVAL_BATCHES and f["protection"]["outside_exact"]==f["protection"]["outside_count"] and f["core_exact"]==f["core_tensors"]
        paired.append({"seed":seed,"fusion_minus_sequential":f["correct"]-s["correct"],"fusion_minus_control":f["correct"]-q["correct"],"protected":protected_ok,"transferred_examples":f["transferred_examples"]})
    gate=all(r["fusion_minus_sequential"]>0 and r["fusion_minus_control"]>0 and r["protected"] and r["transferred_examples"]>0 for r in paired)
    summary=t.seal({"schema":"janus.protected.temporal.fusion.exam.v1","source":source,"baseline_correct":count(bt),"baseline_by_skill":{k:bt[k]["correct"] for k in SKILLS},"total_updates":sum(r["updates"] for r in reports),"arms":[{k:r[k] for k in ("seed","mode","updates","training_examples","teacher_forward_examples","adapter_parameters","forecast","transferred_examples","enabled","correct","lost_baseline_correct","protection","core_exact","core_tensors","final_manifest","wall_seconds")} for r in reports],"paired":paired,"gate":"PASS_RESEARCH_ONLY" if gate else "HOLD","promotion_authority":False,"limitations":["Core frozen and unscoped corpus bypass structural, not learned language preservation under active adapter","Authored narrow first-byte tasks and deterministic full-match router; no semantic router or free-form speech claim","Branches run serially on same runner; matched update and forward counts, measured wall time","Two seeds, weak or zero scoped baseline retention, dev heuristic not learned forecast","No active native admission"]})
    l.write(a.out/"exam.json",summary);print("PROTECTED_TEMPORAL_FUSION="+t.canonical(summary).decode(),flush=True)
if __name__=="__main__":main()
