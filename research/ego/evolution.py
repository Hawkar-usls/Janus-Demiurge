"""EGO R1.4: paired native weight experiment, research-only.
Targets rejected-candidate learning inefficiency, not general intelligence.
"""
import argparse
import hashlib
import json
import pathlib
import random
import subprocess
import time
import torch
import torch.nn.functional as F
from janus_model.model import ByteTokenizer, parameter_count
from janus_model.train_registry import load_checkpoint, save_checkpoint, eval_loss, tokens, batch_from

BASE="f63c8385688391dad17b01907413b190e4348461"
WEIGHTS="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
RECEIPT="e0a9290f699a9c7f351f086b853a04cf760476d1"
ANCHOR="d271d7d585febdc9db3cc773054d626591d2155b3af0c3952b6ec66d60a8a558"
SEEDS=(1729,2718)
STEPS=120
BATCH=8
LR=0.0001
TRAIN=("Q: Loss before {a}, after {b}. Did loss increase?\nJANUS:",
       "Q: Error changed from {a} to {b}. Is the error higher?\nJANUS:")
TEST=("Q: Old loss {a}; new loss {b}. Is new loss larger?\nJANUS:",
      "Q: Before training error {a}; afterward {b}. Did error rise?\nJANUS:")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
def git(*args): return subprocess.check_output(["git",*args]).decode().strip()
def data(templates,lo,hi,n,seed):
    rng=random.Random(seed); out=[]; used=set()
    for i in range(n):
        yes=i%2==0
        while True:
            a,b=rng.sample(range(lo,hi),2)
            if (b>a)!=yes: a,b=b,a
            prompt=templates[(i//2)%len(templates)].format(a=a,b=b)
            if prompt not in used: break
        used.add(prompt)
        out.append({"prompt":prompt,"answer":" yes" if yes else " no"})
    rng.shuffle(out)
    return out

def batch(rows,masked):
    seq=[ByteTokenizer.encode(r["prompt"]+r["answer"],bos=True,eos=True) for r in rows]
    width=max(len(s)-1 for s in seq)
    if width>128: raise ValueError("context overflow")
    xs=[]; ys=[]
    for s,r in zip(seq,rows):
        x=s[:-1]; y=s[1:]
        if masked:
            prompt_len=len(ByteTokenizer.encode(r["prompt"],bos=True))
            y[:prompt_len-1]=[-100]*(prompt_len-1)
        xs.append(x+[0]*(width-len(x))); ys.append(y+[-100]*(width-len(y)))
    return torch.tensor(xs),torch.tensor(ys)

@torch.no_grad()
def exam(model,rows):
    model.eval()
    out=[]
    for row in rows:
        x=torch.tensor([ByteTokenizer.encode(row["prompt"],bos=True)])
        generated=[]
        for _ in range(8):
            logits,_=model(x)
            t=int(logits[0,-1].argmax())
            generated.append(t)
            if t==ByteTokenizer.EOS: break
            x=torch.cat((x,torch.tensor([[t]])),1)
        raw=ByteTokenizer.decode(generated)
        out.append({"prompt":row["prompt"],"expected":row["answer"],"actual":raw,
                    "eos":generated[-1]==ByteTokenizer.EOS,
                    "correct":raw.strip().lower()==row["answer"].strip() and generated[-1]==ByteTokenizer.EOS})
    return out

def main(out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    root=pathlib.Path("janus_model")
    checkpoint=root/"checkpoints/promoted.pt"
    anchor=root/"eval/JANUS_ANCHOR_EVAL-v1.txt"
    receipt=root/"receipts/training-47861785077.json"
    if sha(checkpoint)!=WEIGHTS or sha(anchor)!=ANCHOR or git("hash-object",str(receipt))!=RECEIPT:
        raise ValueError("source identity mismatch")
    source=json.loads(receipt.read_bytes())
    if source["status"]!="REJECTED" or source["candidate_eval_loss"]<=source["incumbent_eval_loss"] or source["candidate_anchor_eval_loss"]<=source["incumbent_anchor_eval_loss"]:
        raise ValueError("repair target mismatch")
    train=data(TRAIN,10,90,160,19)
    test=data(TEST,101,190,64,23)
    assert not ({r["prompt"] for r in train}&{r["prompt"] for r in test})
    # Replay is the exact historical receipt only; frozen anchor is evaluation-only.
    replay=tokens(receipt); protected=tokens(anchor)
    write(out/"contract.json",{"source":BASE,"weights":WEIGHTS,"receipt_blob":RECEIPT,"anchor":ANCHOR,
      "seeds":SEEDS,"steps_per_arm":STEPS,"batch":BATCH,"lr":LR,"arms":["full","answer_only"],
      "train":train,"test":test,"forecast":{"kind":"preregistered_directional_hypothesis_not_calibrated",
      "answer_only_beats_full":True,"anchor_retention":"UNKNOWN"},
      "gate":{"both_seeds":True,"min_correct":48,"min_gain_over_control":4,"protected_item_losses":0,
      "anchor_max_relative_increase":0.0005}})
    incumbent,_=load_checkpoint(checkpoint,expected_sha256=WEIGHTS)
    base_rows=exam(incumbent,test)
    base_loss=eval_loss(incumbent,protected,24,8,1366)
    write(out/"baseline.json",{"rows":base_rows,"anchor_loss":base_loss,"parameters":parameter_count(incumbent)})
    summary=[]
    for seed in SEEDS:
        for arm in ("full","answer_only"):
            torch.manual_seed(seed)
            model,_=load_checkpoint(checkpoint,expected_sha256=WEIGHTS)
            torch.manual_seed(seed)
            opt=torch.optim.AdamW(model.parameters(),lr=LR)
            rng=random.Random(seed)
            g=torch.Generator().manual_seed(seed)
            trace=[]; started=time.monotonic()
            for step in range(STEPS):
                model.train()
                x,y=batch(rng.sample(train,BATCH),arm=="answer_only")
                rx,ry=batch_from(replay,BATCH,128,g)
                opt.zero_grad()
                logits,_=model(x)
                loss=F.cross_entropy(logits.reshape(-1,258),y.reshape(-1))
                _,r_loss=model(rx,ry)
                total=loss+0.25*r_loss
                if not torch.isfinite(total): raise ValueError("nonfinite loss")
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step()
                trace.append(float(total.detach()))
            result=exam(model,test)
            al=eval_loss(model,protected,24,8,1366)
            name=f"{seed}-{arm}"
            dest=out/(name+".pt")
            save_checkpoint(dest,model,{"source":WEIGHTS,"seed":seed,"arm":arm,"steps":STEPS,"promotion":False})
            row={"seed":seed,"arm":arm,"correct":sum(r["correct"] for r in result),
                 "protected_losses":sum(a["correct"] and not b["correct"] for a,b in zip(base_rows,result)),
                 "anchor_loss":al,"checkpoint_sha256":sha(dest),"seconds":time.monotonic()-started}
            write(out/(name+".json"),{"summary":row,"rows":result,"loss_trace":trace})
            summary.append(row)
    comparisons=[]
    for seed in SEEDS:
        c,a=[r for r in summary if r["seed"]==seed]
        comparisons.append({"seed":seed,"gain":a["correct"]-c["correct"],"pass":a["correct"]>=48 and a["correct"]-c["correct"]>=4 and a["protected_losses"]==0 and a["anchor_loss"]<=base_loss*1.0005})
    if sha(checkpoint)!=WEIGHTS: raise ValueError("promoted weights changed")
    write(out/"result.json",{"status":"SHADOW_PASS" if all(c["pass"] for c in comparisons) else "SHADOW_FAIL",
      "baseline_correct":sum(r["correct"] for r in base_rows),"baseline_anchor":base_loss,"runs":summary,
      "comparisons":comparisons,"independent_custody":False,"native_admission":False,
      "new_score":None,"ego_tears":"LOCKED","paid_model_calls":0})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=pathlib.Path,required=True)
    main(p.parse_args().out)
