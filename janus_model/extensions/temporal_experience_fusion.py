"""Equal gradient-budget temporal experience experiment on actual archived native weights.
Separate experimental branch weights; no production promotion authority.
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
STEPS=40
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
def train(model,groups,seed,teacher=None,exchange=False):
    torch.manual_seed(seed);model.train();opt=torch.optim.AdamW(model.parameters(),lr=.0003);losses=[]
    if teacher is not None:teacher.eval()
    for group in groups:
        x,pos,y=batch(group,model);opt.zero_grad(set_to_none=True);z=logits(model,x,pos);loss=F.cross_entropy(z,y)
        if teacher is not None:
            with torch.no_grad():q=logits(teacher,x,pos)
            kl=F.kl_div(F.log_softmax(z[BATCH//2:]/2,dim=-1),F.softmax(q[BATCH//2:]/2,dim=-1),reduction="batchmean")*4
            # Both controls execute identical teacher forwards and KL graph.
            loss=loss+kl*(.5 if exchange else 0.)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.item()))
    return losses
def store(model,path,base):
    path.mkdir(parents=True,exist_ok=True);m,raw=p.export_native(model,base);p.save(path/"genome.json",p.canonical(m)+b"\n");p.save(path/"tensors.bin",raw);return m["sha256"]
def count(x):return sum(v["correct"] for v in x.values())
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    c.configure();base,source=recall(a.archive);a.out.mkdir(parents=True,exist_ok=True)
    train_data=rows("train");dev=rows("dev");test=rows("test")
    sets=[{r["prompt"] for rs in v.values() for r in rs} for v in (train_data,dev,test)]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i+1,3)):raise ValueError("LEAK")
    baseline=evaluate(base,test);anchor_base=anchor(base);results=[]
    for seed in SEEDS:
        groups=schedule(train_data,seed)
        for mode in MODES:
            start=time.monotonic();receiver=copy.deepcopy(base);teacher=copy.deepcopy(base)
            la=train(receiver,groups[0],seed+1)
            if mode=="sequential":
                lb=train(receiver,groups[1],seed+2);teacher=copy.deepcopy(receiver)
            else:lb=train(teacher,groups[1],seed+2)
            before=evaluate(receiver,dev);td=evaluate(teacher,dev)
            # Pre-fusion dev heuristic, not a trained predictor.
            forecast={"predicted_gain":td["parity"]["correct"]>before["parity"]["correct"],"teacher_parity":td["parity"]["correct"],"receiver_parity":before["parity"]["correct"],"method":"DEV_COMPARISON_HEURISTIC"}
            folder=a.out/str(seed)/mode;folder.mkdir(parents=True,exist_ok=True)
            l.write(folder/"forecast.json",t.seal(forecast))
            teacher_id=store(teacher,folder/"teacher",MANIFEST)
            receiver_id=store(receiver,folder/"pre_fusion",MANIFEST)
            lc=train(receiver,groups[2],seed+3,teacher,mode=="fusion")
            result=evaluate(receiver,test);anc=anchor(receiver)
            lost=sum(b["correct"] and not z["correct"] for k in test for b,z in zip(baseline[k]["rows"],result[k]["rows"]))
            gained=sum(not b["correct"] and z["correct"] for k in test for b,z in zip(baseline[k]["rows"],result[k]["rows"]))
            final=store(receiver,folder/"final",MANIFEST)
            row={"seed":seed,"mode":mode,"updates":3*STEPS,"training_examples":3*STEPS*BATCH,"teacher_forward_examples":STEPS*BATCH,"forward_width":64,"forecast":forecast,"teacher_manifest":teacher_id,"pre_fusion_manifest":receiver_id,"final_manifest":final,"losses":la+lb+lc,"dev_before":before,"dev_teacher":td,"test":result,"test_correct":count(result),"lost_baseline_correct":lost,"gained_baseline_correct":gained,"anchor_nll":anc,"wall_seconds":time.monotonic()-start}
            l.write(folder/"report.json",t.seal(row));results.append(row)
    paired=[]
    for seed in SEEDS:
        d={v["mode"]:v for v in results if v["seed"]==seed};f=d["fusion"];s=d["sequential"];q=d["parallel_control"]
        paired.append({"seed":seed,"fusion":f["test_correct"],"sequential":s["test_correct"],"parallel_control":q["test_correct"],"fusion_minus_sequential":f["test_correct"]-s["test_correct"],"fusion_minus_control":f["test_correct"]-q["test_correct"],"forecast_gain_matches_control_comparison":f["forecast"]["predicted_gain"]==(f["test"]["parity"]["correct"]>q["test"]["parity"]["correct"]),"protected_gate":f["lost_baseline_correct"]==0 and f["anchor_nll"]<=anchor_base})
    gate=all(r["fusion_minus_sequential"]>0 and r["fusion_minus_control"]>0 and r["protected_gate"] for r in paired)
    report=t.seal({"schema":"janus.temporal.experience.fusion.exam.v1","source":source,"baseline":baseline,"baseline_anchor_nll":anchor_base,"paired":paired,"total_updates":sum(r["updates"] for r in results),"arms": [{"seed":r["seed"],"mode":r["mode"],"test_correct":r["test_correct"],"anchor_nll":r["anchor_nll"],"lost":r["lost_baseline_correct"],"gained":r["gained_baseline_correct"],"wall_seconds":r["wall_seconds"]} for r in results],"gate":"PASS_RESEARCH_ONLY" if gate else "HOLD","promotion_authority":False,"budget_scope":"MATCHED_UPDATES_EXAMPLES_WIDTH_AND_TEACHER_FORWARD; WALL_COST_MEASURED_NOT_EQUAL","limitations":["Authored narrow tasks, two seeds, no independent external exam","Weights-only historical recovery, not optimizer continuity","Sequential phases reset optimizer identically to other arms; independent branches run serially on one CPU","Dev heuristic forecast, not externally preregistered timestamp","No cross-runner or production admission"]})
    l.write(a.out/"exam.json",report);print("TEMPORAL_EXPERIENCE_FUSION="+t.canonical({k:v for k,v in report.items() if k!="baseline"}).decode(),flush=True)
if __name__=="__main__":main()
