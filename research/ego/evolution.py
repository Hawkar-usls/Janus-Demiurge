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

# R1.4B: first repair iteration on the actual native checkpoint.
# Retains the original R1.4 experiment above for reproducibility.
def paired_rows(pool, templates, n, seed, excluded=()):
    rng = random.Random(seed)
    forbidden = set(excluded)
    available = [(a,b) for a in pool for b in pool if a < b and (a,b) not in forbidden]
    chosen = rng.sample(available, n)
    rows = []
    for i,(a,b) in enumerate(chosen):
        template = templates[i % len(templates)]
        rows.append([{"prompt":template.format(a=a,b=b),"answer":" yes","pair":[a,b]},
                     {"prompt":template.format(a=b,b=a),"answer":" no","pair":[a,b]}])
    return rows, chosen

def flatten(pairs):
    return [r for p in pairs for r in p]

def pair_stats(rows):
    from collections import Counter
    return {"correct":sum(r["correct"] for r in rows),
            "both_correct":sum(rows[i]["correct"] and rows[i+1]["correct"] for i in range(0,len(rows),2)),
            "outputs":dict(Counter(r["actual"].strip().lower() for r in rows)),
            "terminated":sum(r["eos"] for r in rows),"total":len(rows)}

def tensor_digest(model):
    h=hashlib.sha256()
    for name,t in model.named_parameters():
        h.update(name.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        h.update(bytes(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
    return h.hexdigest()

def repair(out):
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
    if source["status"]!="REJECTED":
        raise ValueError("source rejection missing")
    train_templates=("Q: Loss went from {a} to {b}. Did it increase?\nJANUS:",
                     "Q: Error before {a}, after {b}. Is it higher now?\nJANUS:",
                     "Q: Initial loss {a}, final loss {b}. Was there an increase?\nJANUS:",
                     "Q: Error was {a}; now {b}. Did the error rise?\nJANUS:")
    test_templates=("Q: Previous error {a}; current error {b}. Is current error greater?\nJANUS:",
                    "Q: The loss moved from {a} to {b}. Has the loss grown?\nJANUS:")
    train, used=paired_rows(range(10,90),train_templates,128,413)
    familiar, familiar_keys=paired_rows(range(10,90),test_templates,32,419,used)
    novel, novel_keys=paired_rows(range(101,190),test_templates,32,421)
    test={"new_pairs":flatten(familiar),"new_range":flatten(novel)}
    train_flat=flatten(train)
    if set(used)&set(familiar_keys) or set(used)&set(novel_keys):
        raise ValueError("pair leakage")
    if {r["prompt"] for r in train_flat}&{r["prompt"] for rs in test.values() for r in rs}:
        raise ValueError("prompt leakage")
    seeds=(31415,92653)
    arms=("answer_control","paired","paired_distill")
    steps=320
    lr=0.0002
    incumbent,_=load_checkpoint(checkpoint,expected_sha256=WEIGHTS)
    incumbent.eval()
    replay=tokens(receipt)
    protected=tokens(anchor)
    before_digest=tensor_digest(incumbent)
    base={k:exam(incumbent,rs) for k,rs in test.items()}
    base_loss=eval_loss(incumbent,protected,24,8,1366)
    write(out/"contract.json",{"version":"R1.4B","source":BASE,"weights":WEIGHTS,
        "previous_run":47880399199,"previous_artifact":16088080907,
        "previous_artifact_digest":"270bcdd6ac81c266c4d01f9a5f1afeeed46be54b68e14e7cd1402fcb3fdc330f",
        "previous_status":"SHADOW_FAIL","previous_correct":[32,32,32,32],
        "target":"paired semantic discrimination and retention; not free speech",
        "seeds":seeds,"arms":arms,"steps":steps,"lr":lr,"pairs_per_batch":4,
        "train":train_flat,"test":test,"trainable":"blocks.layers.1 only",
        "replay":"historical receipt only; narrow retention proxy",
        "forecast":{"kind":"preregistered hypothesis not calibrated TACHYON",
                    "paired_better_than_control":True,"distill_reduces_anchor_regression":True},
        "gate":{"min_correct_per_cell":48,"min_pairs_per_cell":24,"min_gain_per_cell":4,
                "protected_losses":0,"anchor_max_relative_increase":0.0005}})
    write(out/"baseline.json",{"cells":{k:pair_stats(v) for k,v in base.items()},
          "rows":base,"anchor_loss":base_loss,"tensor_digest":before_digest})
    summary=[]
    for seed in seeds:
        for arm in arms:
            model,_=load_checkpoint(checkpoint,expected_sha256=WEIGHTS)
            torch.manual_seed(seed)
            for name,p in model.named_parameters():
                p.requires_grad_(name.startswith("blocks.layers.1."))
            active=[p for p in model.parameters() if p.requires_grad]
            if not active:
                raise ValueError("empty trainable block")
            frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
            opt=torch.optim.AdamW(active,lr=lr,weight_decay=0)
            rng=random.Random(seed)
            g=torch.Generator().manual_seed(seed)
            trace=[]
            started=time.monotonic()
            for step in range(steps):
                model.train()
                rows=flatten(rng.sample(train,4))
                x,y=batch(rows,True)
                rx,ry=batch_from(replay,8,128,g)
                opt.zero_grad()
                logits,_=model(x)
                ce=F.cross_entropy(logits.reshape(-1,258),y.reshape(-1))
                # First distinguishing answer byte follows the shared leading space.
                positions=[len(ByteTokenizer.encode(r["prompt"],bos=True)) for r in rows]
                margins=logits[torch.arange(len(rows)),positions,ord("y")]-logits[torch.arange(len(rows)),positions,ord("n")]
                pair_loss=F.softplus(1.0-(margins[0::2]-margins[1::2])).mean()
                r_logits,r_loss=model(rx,ry)
                with torch.no_grad():
                    teacher,_=incumbent(rx)
                kl=F.kl_div(F.log_softmax(r_logits,dim=-1),F.softmax(teacher,dim=-1),reduction="none").sum(-1).mean()
                total=ce+0.25*r_loss+(0.0 if arm=="answer_control" else 0.5)*pair_loss+(2.0 if arm=="paired_distill" else 0.0)*kl
                if not torch.isfinite(total):
                    raise ValueError("nonfinite loss")
                total.backward()
                torch.nn.utils.clip_grad_norm_(active,1.0)
                opt.step()
                trace.append({"step":step+1,"ce":float(ce.detach()),"pair":float(pair_loss.detach()),
                              "replay":float(r_loss.detach()),"kl":float(kl.detach())})
            if any(not torch.equal(p,frozen[n]) for n,p in model.named_parameters() if n in frozen):
                raise ValueError("frozen parameter changed")
            digest=tensor_digest(model)
            if digest==before_digest:
                raise ValueError("no actual weight change")
            results={k:exam(model,rs) for k,rs in test.items()}
            al=eval_loss(model,protected,24,8,1366)
            name=f"{seed}-{arm}"
            dest=out/(name+".pt")
            save_checkpoint(dest,model,{"source":WEIGHTS,"seed":seed,"arm":arm,"steps":steps,"promotion":False})
            row={"seed":seed,"arm":arm,"cells":{k:pair_stats(v) for k,v in results.items()},
                 "protected_losses":sum(a["correct"] and not b["correct"] for k in test for a,b in zip(base[k],results[k])),
                 "anchor_loss":al,"anchor_relative_change":al/base_loss-1,
                 "checkpoint_sha256":sha(dest),"tensor_digest":digest,
                 "trainable_parameters":sum(p.numel() for p in active),"seconds":time.monotonic()-started}
            write(out/(name+".json"),{"summary":row,"rows":results,"trace":trace})
            summary.append(row)
    comparisons=[]
    for seed in seeds:
        c,p,d=[r for r in summary if r["seed"]==seed]
        for candidate in (p,d):
            gains={k:candidate["cells"][k]["correct"]-c["cells"][k]["correct"] for k in test}
            passed=all(candidate["cells"][k]["correct"]>=48 and candidate["cells"][k]["both_correct"]>=24 and gains[k]>=4 for k in test)
            passed=passed and candidate["protected_losses"]==0 and candidate["anchor_loss"]<=base_loss*1.0005
            comparisons.append({"seed":seed,"arm":candidate["arm"],"gains":gains,"pass":passed})
    if sha(checkpoint)!=WEIGHTS or tensor_digest(incumbent)!=before_digest:
        raise ValueError("incumbent mutated")
    passing=[arm for arm in arms[1:] if all(c["pass"] for c in comparisons if c["arm"]==arm)]
    write(out/"result.json",{"version":"R1.4B","status":"SHADOW_PASS" if passing else "SHADOW_FAIL",
         "baseline_cells":{k:pair_stats(v) for k,v in base.items()},"baseline_anchor":base_loss,
         "runs":summary,"comparisons":comparisons,"passing_arms":passing,
         "independent_custody":False,"native_admission":False,"new_score":None,"ego_tears":"LOCKED","paid_model_calls":0})


# R1.4C: train factorized representations, compare native generation without
# auxiliary heads or numeric parsing at inference. No change to production.
def crystal_pairs(pool, templates, count, seed, excluded=()):
    rng=random.Random(seed)
    excluded=set(excluded)
    keys=[(a,b) for a in pool for b in pool if a<b and (a,b) not in excluded]
    chosen=rng.sample(keys,count)
    result=[]
    for i,(a,b) in enumerate(chosen):
        template,direction=templates[i%len(templates)]
        pair=[]
        for left,right in ((a,b),(b,a)):
            relation=int(right>left)
            answer=relation if direction==1 else 1-relation
            pair.append({"prompt":template.format(a=left,b=right),"answer":" yes" if answer else " no",
                         "digits":[int(c) for c in str(left)+str(right)],
                         "relation":relation,"direction":direction,"key":[a,b]})
        # yes first for the contrastive objective, irrespective of wording
        result.append(sorted(pair,key=lambda r:r["answer"]!=" yes"))
    return result,chosen

def crystal(out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    root=pathlib.Path("janus_model")
    checkpoint=root/"checkpoints/promoted.pt"
    anchor=root/"eval/JANUS_ANCHOR_EVAL-v1.txt"
    receipt=root/"receipts/training-47861785077.json"
    if sha(checkpoint)!=WEIGHTS or sha(anchor)!=ANCHOR or git("hash-object",str(receipt))!=RECEIPT:
        raise ValueError("source identity mismatch")
    train_templates=(
        ("Q: Loss was {a}, now {b}. Did it increase?\nJANUS:",1),
        ("Q: Error before {a}, after {b}. Did it decrease?\nJANUS:",0),
        ("Q: Start {a}, end {b}. Is the end greater?\nJANUS:",1),
        ("Q: Initial error {a}, final error {b}. Is final smaller?\nJANUS:",0))
    held_templates=(
        ("Q: Previous loss {a}; current loss {b}. Is it higher now?\nJANUS:",1),
        ("Q: The error moved from {a} to {b}. Has it fallen?\nJANUS:",0),
        ("Q: Old value {a}; new value {b}. Is the new value larger?\nJANUS:",1),
        ("Q: At first {a}; afterward {b}. Is the later value lower?\nJANUS:",0))
    pool=range(200,700)
    tr,used=crystal_pairs(pool,train_templates,512,811)
    dev,dev_keys=crystal_pairs(pool,train_templates,32,813,used)
    familiar,familiar_keys=crystal_pairs(pool,held_templates,64,817,used+dev_keys)
    novel,novel_keys=crystal_pairs(range(700,900),held_templates,64,819)
    cohorts=[set(used),set(dev_keys),set(familiar_keys),set(novel_keys)]
    if any(a&b for i,a in enumerate(cohorts) for b in cohorts[i+1:]):
        raise ValueError("unordered pair leakage")
    train_flat=flatten(tr)
    test={"new_wording":flatten(familiar),"new_range":flatten(novel)}
    if {r["prompt"] for r in train_flat}&{r["prompt"] for rs in test.values() for r in rs}:
        raise ValueError("prompt leakage")
    seeds=(8357,9127)
    arms=("contrast_control","factorized","factorized_protected")
    steps=480
    incumbent,_=load_checkpoint(checkpoint,expected_sha256=WEIGHTS)
    incumbent.eval()
    replay=tokens(receipt)
    protected=tokens(anchor)
    original_digest=tensor_digest(incumbent)
    base={k:exam(incumbent,rs) for k,rs in test.items()}
    base_loss=eval_loss(incumbent,protected,24,8,1366)
    write(out/"contract.json",{"version":"R1.4C","source":BASE,"weights":WEIGHTS,
        "previous_run":47884016526,"previous_artifact":16087088975,
        "previous_artifact_digest":"2ad67871459e40deb7a466a6a6e9d322e6451922c09b705d3bc786102f2e249b",
        "previous_status":"SHADOW_FAIL","previous_best_familiar":40,
        "previous_best_novel":34,"previous_best_anchor_relative":0.1181738807036139,
        "seeds":seeds,"arms":arms,"max_steps":steps,"train":train_flat,"dev":flatten(dev),"test":test,
        "auxiliary":"six digit roles, numeric relation and question direction from final prompt hidden state; training only",
        "forecast":{"kind":"preregistered directional hypothesis, not calibrated TACHYON",
                    "factorized_improves_pair_accuracy":True,"projection_reduces_replay_regression":True},
        "budget":"fixed matched cap; protected actual step may be projected or zeroed, no exam-based stopping",
        "gate":{"min_correct_per_cell":96,"min_pairs_per_cell":48,"min_gain_per_cell":8,
                "protected_losses":0,"anchor_max_relative_increase":0.0005},
        "scope":"synthetic numeric relations; independent custody absent"})
    write(out/"baseline.json",{"cells":{k:pair_stats(v) for k,v in base.items()},"rows":base,
                              "anchor_loss":base_loss,"tensor_digest":original_digest})
    summary=[]
    for seed in seeds:
        for arm in arms:
            model,_=load_checkpoint(checkpoint,expected_sha256=WEIGHTS)
            torch.manual_seed(seed)
            for name,p in model.named_parameters():
                p.requires_grad_(name.startswith("blocks.layers.1."))
            active=[p for p in model.parameters() if p.requires_grad]
            if not active: raise ValueError("missing native block")
            frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
            aux=torch.nn.Linear(model.config.d_model,64)
            opt=torch.optim.AdamW(active+list(aux.parameters()),lr=0.0002,weight_decay=0)
            rng=random.Random(seed)
            g=torch.Generator().manual_seed(seed)
            trace=[]
            started=time.monotonic()
            for step in range(steps):
                model.train()
                rows=flatten(rng.sample(tr,4))
                x,y=batch(rows,True)
                rx,ry=batch_from(replay,8,128,g)
                opt.zero_grad()
                captured=[]
                handle=model.norm.register_forward_hook(lambda m,i,o: captured.append(o))
                try:
                    logits,_=model(x)
                finally:
                    handle.remove()
                prompt_end=[len(ByteTokenizer.encode(r["prompt"],bos=True))-1 for r in rows]
                z=captured[0][torch.arange(len(rows)),prompt_end]
                pred=aux(z)
                digit_loss=F.cross_entropy(pred[:,:60].reshape(-1,10),torch.tensor([r["digits"] for r in rows]).reshape(-1))
                relation_loss=F.cross_entropy(pred[:,60:62],torch.tensor([r["relation"] for r in rows]))
                direction_loss=F.cross_entropy(pred[:,62:64],torch.tensor([r["direction"] for r in rows]))
                ce=F.cross_entropy(logits.reshape(-1,258),y.reshape(-1))
                pos=[p+1 for p in prompt_end]
                margins=logits[torch.arange(len(rows)),pos,ord("y")]-logits[torch.arange(len(rows)),pos,ord("n")]
                contrast=F.softplus(1.0-(margins[0::2]-margins[1::2])).mean()
                rlogits,rloss=model(rx,ry)
                with torch.no_grad():
                    teacher,_=incumbent(rx)
                kl=F.kl_div(F.log_softmax(rlogits,dim=-1),F.softmax(teacher,dim=-1),reduction="none").sum(-1).mean()
                factor=digit_loss+relation_loss+direction_loss
                total=ce+0.5*contrast+0.25*rloss+2.0*kl+(0.0 if arm=="contrast_control" else 0.5)*factor
                # Identical diagnostic compute in every arm. Evaluation-mode replay
                # gradient is a local protection proxy, never the sealed anchor.
                model.eval()
                _,proxy=model(rx,ry)
                pg=torch.autograd.grad(proxy,active)
                model.train()
                if not torch.isfinite(total) or any(not torch.isfinite(v).all() for v in pg):
                    raise ValueError("nonfinite objective")
                total.backward()
                torch.nn.utils.clip_grad_norm_(active+list(aux.parameters()),1.0)
                old=[p.detach().clone() for p in active]
                opt.step()
                with torch.no_grad():
                    delta=[p-o for p,o in zip(active,old)]
                    dot=sum(float((d*v).sum()) for d,v in zip(delta,pg))
                    norm2=sum(float((v*v).sum()) for v in pg)
                    projected=False
                    if arm=="factorized_protected" and dot>0:
                        projected=True
                        if norm2>1e-20:
                            for p,v in zip(active,pg): p.sub_(v*(dot/norm2))
                        else:
                            for p,o in zip(active,old): p.copy_(o)
                    actual=[p-o for p,o in zip(active,old)]
                    actual_dot=sum(float((d*v).sum()) for d,v in zip(actual,pg))
                    if arm=="factorized_protected" and actual_dot>1e-7:
                        for p,o in zip(active,old): p.copy_(o)
                        actual_dot=0.0
                # Optimizer moments are not projected; next step is independently constrained.
                trace.append({"step":step+1,"ce":float(ce.detach()),"factor":float(factor.detach()),
                              "contrast":float(contrast.detach()),"replay":float(rloss.detach()),
                              "forecast_raw_proxy_delta":dot,"forecast_applied_proxy_delta":actual_dot,
                              "projected":projected})
                if (step+1)%120==0:
                    observed=exam(model,flatten(dev))
                    trace[-1]["dev"]=pair_stats(observed)
            if any(not torch.equal(p,frozen[n]) for n,p in model.named_parameters() if n in frozen):
                raise ValueError("frozen parameter changed")
            digest=tensor_digest(model)
            if digest==original_digest: raise ValueError("no native weight change")
            results={k:exam(model,rs) for k,rs in test.items()}
            al=eval_loss(model,protected,24,8,1366)
            name=f"{seed}-{arm}"
            dest=out/(name+".pt")
            save_checkpoint(dest,model,{"source":WEIGHTS,"seed":seed,"arm":arm,"steps":steps,"promotion":False})
            aux_dest=out/(name+"-aux.pt")
            torch.save(aux.state_dict(),aux_dest)
            row={"seed":seed,"arm":arm,"cells":{k:pair_stats(v) for k,v in results.items()},
                 "protected_losses":sum(a["correct"] and not b["correct"] for k in test for a,b in zip(base[k],results[k])),
                 "anchor_loss":al,"anchor_relative_change":al/base_loss-1,"checkpoint_sha256":sha(dest),
                 "aux_sha256":sha(aux_dest),"tensor_digest":digest,"trainable_parameters":sum(p.numel() for p in active),
                 "projection_count":sum(t["projected"] for t in trace),"seconds":time.monotonic()-started}
            write(out/(name+".json"),{"summary":row,"rows":results,"trace":trace})
            summary.append(row)
    comparisons=[]
    for seed in seeds:
        c,p,d=[r for r in summary if r["seed"]==seed]
        for candidate in (p,d):
            gains={k:candidate["cells"][k]["correct"]-c["cells"][k]["correct"] for k in test}
            passed=all(candidate["cells"][k]["correct"]>=96 and candidate["cells"][k]["both_correct"]>=48 and gains[k]>=8 for k in test)
            passed=passed and candidate["protected_losses"]==0 and candidate["anchor_loss"]<=base_loss*1.0005
            comparisons.append({"seed":seed,"arm":candidate["arm"],"gains":gains,"pass":passed})
    if sha(checkpoint)!=WEIGHTS or tensor_digest(incumbent)!=original_digest: raise ValueError("incumbent mutated")
    passing=[arm for arm in arms[1:] if all(c["pass"] for c in comparisons if c["arm"]==arm)]
    write(out/"result.json",{"version":"R1.4C","status":"SHADOW_PASS" if passing else "SHADOW_FAIL",
         "baseline_cells":{k:pair_stats(v) for k,v in base.items()},"baseline_anchor":base_loss,
         "runs":summary,"comparisons":comparisons,"passing_arms":passing,
         "independent_custody":False,"native_admission":False,"new_score":None,"ego_tears":"LOCKED","paid_model_calls":0})


# R1.4D: frozen representation probes and isolated native residual adapters.
# Probe and adapter labels are never supplied at inference.
def diagnostic_labels(rows):
    return (torch.tensor([r["digits"] for r in rows],dtype=torch.long),
            torch.tensor([r["relation"] for r in rows],dtype=torch.long),
            torch.tensor([r["direction"] for r in rows],dtype=torch.long))

def diagnostic_loss(logits,labels):
    digits,rel,direction=labels
    return (F.cross_entropy(logits[:,:80].reshape(-1,10),digits.reshape(-1))+
            F.cross_entropy(logits[:,80:82],rel)+F.cross_entropy(logits[:,82:84],direction))

def diagnostic_scores(logits,labels):
    digits,rel,direction=labels
    d=logits[:,:80].reshape(-1,8,10).argmax(-1)
    return {"rows":len(rel),"digit_correct":int((d==digits).sum()),
            "all_digits_correct":int((d==digits).all(-1).sum()),
            "relation_correct":int((logits[:,80:82].argmax(-1)==rel).sum()),
            "direction_correct":int((logits[:,82:84].argmax(-1)==direction).sum())}

def prompt_batch(rows):
    seq=[ByteTokenizer.encode(r["prompt"],bos=True) for r in rows]
    lengths=torch.tensor([len(s) for s in seq],dtype=torch.long)
    width=int(lengths.max())
    if width>128: raise ValueError("context overflow")
    return torch.tensor([s+[0]*(width-len(s)) for s in seq]),lengths

def pool_rep(hidden,lengths):
    ids=torch.arange(len(lengths))
    mask=torch.arange(hidden.shape[1])[None,:]<lengths[:,None]
    avg=(hidden*mask[:,:,None]).sum(1)/lengths[:,None]
    return torch.cat((hidden[ids,lengths-1],avg),dim=-1)

@torch.no_grad()
def frozen_features(model,rows):
    model.eval()
    layers={"embedding":model.token,"block0":model.blocks.layers[0],"block1":model.blocks.layers[1]}
    chunks={k:[] for k in layers}
    for offset in range(0,len(rows),32):
        x,lengths=prompt_batch(rows[offset:offset+32])
        seen={}
        hooks=[m.register_forward_hook(lambda m,i,o,k=k:seen.__setitem__(k,o)) for k,m in layers.items()]
        try: model(x)
        finally:
            for h in hooks: h.remove()
        for k in layers: chunks[k].append(pool_rep(seen[k],lengths))
    return {k:torch.cat(v) for k,v in chunks.items()}

class SemanticResidual(torch.nn.Module):
    def __init__(self,width,rank=16):
        super().__init__()
        self.down=torch.nn.Linear(width,rank,bias=False)
        self.up=torch.nn.Linear(rank,width,bias=False)
        torch.nn.init.zeros_(self.up.weight)
    def forward(self,x):
        return self.up(F.gelu(self.down(x)))

def diagnostic(out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    root=pathlib.Path("janus_model")
    checkpoint=root/"checkpoints/promoted.pt"
    anchor=root/"eval/JANUS_ANCHOR_EVAL-v1.txt"
    receipt=root/"receipts/training-47861785077.json"
    if sha(checkpoint)!=WEIGHTS or sha(anchor)!=ANCHOR or git("hash-object",str(receipt))!=RECEIPT:
        raise ValueError("source identity mismatch")
    train_templates=(
        ("Q: Value changed from {a} to {b}. Did it rise?\nJANUS:",1),
        ("Q: Before {a}, after {b}. Did the value fall?\nJANUS:",0),
        ("Q: Initial {a}, final {b}. Is final greater?\nJANUS:",1),
        ("Q: Old error {a}, new error {b}. Is new error smaller?\nJANUS:",0))
    test_templates=(
        ("Q: Earlier value {a}; later value {b}. Is later higher?\nJANUS:",1),
        ("Q: Previously {a}; currently {b}. Has the value declined?\nJANUS:",0),
        ("Q: Error went from {a} to {b}. Is the latter larger?\nJANUS:",1),
        ("Q: First value {a}; second value {b}. Is second lower?\nJANUS:",0))
    tr,used=crystal_pairs(range(1000,1500),train_templates,384,1401)
    dev,devkeys=crystal_pairs(range(1000,1500),train_templates,32,1403,used)
    familiar,fkeys=crystal_pairs(range(1000,1500),test_templates,64,1405,used+devkeys)
    novel,nkeys=crystal_pairs(range(1600,1900),test_templates,64,1407)
    cohorts=[set(used),set(devkeys),set(fkeys),set(nkeys)]
    if any(a&b for i,a in enumerate(cohorts) for b in cohorts[i+1:]):
        raise ValueError("pair leakage")
    train=flatten(tr)
    development=flatten(dev)
    test={"new_wording":flatten(familiar),"new_range":flatten(novel)}
    if {r["prompt"] for r in train}&{r["prompt"] for rows in test.values() for r in rows}:
        raise ValueError("prompt leakage")
    seeds=(1423,1451)
    arms=("early_ce","early_factor","late_ce","late_factor")
    steps=240
    parent,_=load_checkpoint(checkpoint,expected_sha256=WEIGHTS)
    parent.eval()
    for p in parent.parameters(): p.requires_grad_(False)
    digest=tensor_digest(parent)
    replay=tokens(receipt)
    protected=tokens(anchor)
    base={k:exam(parent,v) for k,v in test.items()}
    base_loss=eval_loss(parent,protected,24,8,1366)
    write(out/"contract.json",{"version":"R1.4D","source":BASE,"weights":WEIGHTS,
          "previous_run":47884888648,"previous_artifact":16088159430,
          "previous_artifact_digest":"868ca81c06b0f537fde09db1106b05256f0fa70375af04ee1211f6f1817ac9fc",
          "previous_status":"SHADOW_FAIL","previous_best_anchor_relative":0.08497259755997999,
          "train":train,"dev":development,"test":test,"seeds":seeds,"arms":arms,
          "steps_per_arm":steps,"adapter_rank":16,"probe_steps":120,
          "forecast":"choose block with higher dev relation readout; compare against final factor arms; ties abstain",
          "budget":"matched cap, dev checkpoint at 80 before remaining 160; no independent FLOW controller",
          "gate":{"correct_per_cell":96,"both_correct_per_cell":48,"gain_over_same_layer_ce_per_cell":8,
                  "active_anchor_max_relative_increase":0.0005,"disabled_anchor_exact":True},
          "scope":"synthetic four-digit numeric relations; no independent custody or production routing"})
    write(out/"baseline.json",{"rows":base,"cells":{k:pair_stats(v) for k,v in base.items()},
                              "anchor_loss":base_loss,"tensor_digest":digest})
    # Train matched linear probes on frozen prompt features only; shuffled
    # relation labels are a negative control. Dev chooses forecast, exam does not.
    feature_train=frozen_features(parent,train)
    feature_dev=frozen_features(parent,development)
    feature_test={k:frozen_features(parent,v) for k,v in test.items()}
    labels=diagnostic_labels(train)
    devlabels=diagnostic_labels(development)
    probes=[]
    for layer in feature_train:
        for shuffled in (False,True):
            torch.manual_seed(1511)
            head=torch.nn.Linear(feature_train[layer].shape[-1],84)
            opt=torch.optim.AdamW(head.parameters(),lr=0.003)
            g=torch.Generator().manual_seed(1513)
            relation=labels[1][torch.randperm(len(train),generator=g)] if shuffled else labels[1]
            target=(labels[0],relation,labels[2])
            for _ in range(120):
                ix=torch.randperm(len(train),generator=g)[:64]
                opt.zero_grad()
                loss=diagnostic_loss(head(feature_train[layer][ix]),tuple(t[ix] for t in target))
                loss.backward(); opt.step()
            with torch.no_grad():
                row={"layer":layer,"shuffled_relation":shuffled,
                     "dev":diagnostic_scores(head(feature_dev[layer]),devlabels),
                     "exam":{k:diagnostic_scores(head(feature_test[k][layer]),diagnostic_labels(v)) for k,v in test.items()}}
            name="probe-"+layer+("-shuffled" if shuffled else "")
            torch.save(head.state_dict(),out/(name+".pt"))
            probes.append(row)
    write(out/"probes.json",probes)
    early=next(r["dev"]["relation_correct"] for r in probes if r["layer"]=="block0" and not r["shuffled_relation"])
    late=next(r["dev"]["relation_correct"] for r in probes if r["layer"]=="block1" and not r["shuffled_relation"])
    predicted="early" if early>late else "late" if late>early else "ABSTAIN"
    write(out/"forecast.json",{"kind":"dev linear-readout heuristic, not calibrated TACHYON",
                               "early_relation":early,"late_relation":late,"predicted":predicted})
    summary=[]
    for seed in seeds:
        for arm in arms:
            torch.manual_seed(seed)
            adapter=SemanticResidual(parent.config.d_model)
            aux=torch.nn.Linear(parent.config.d_model*2,84)
            opt=torch.optim.AdamW(list(adapter.parameters())+list(aux.parameters()),lr=0.001,weight_decay=0)
            layer=0 if arm.startswith("early") else 1
            apply_handle=parent.blocks.layers[layer].register_forward_hook(lambda m,i,o:o+adapter(o))
            rng=random.Random(seed)
            g=torch.Generator().manual_seed(seed)
            trace=[]
            started=time.monotonic()
            initial_adapter=tensor_digest(adapter)
            try:
                for step in range(steps):
                    rows=flatten(rng.sample(tr,4))
                    x,y=batch(rows,True)
                    rx,ry=batch_from(replay,8,128,g)
                    opt.zero_grad()
                    captured=[]
                    h=parent.norm.register_forward_hook(lambda m,i,o:captured.append(o))
                    try: logits,_=parent(x)
                    finally: h.remove()
                    lengths=torch.tensor([len(ByteTokenizer.encode(r["prompt"],bos=True)) for r in rows])
                    factor=diagnostic_loss(aux(pool_rep(captured[0],lengths)),diagnostic_labels(rows))
                    ce=F.cross_entropy(logits.reshape(-1,258),y.reshape(-1))
                    margins=logits[torch.arange(len(rows)),lengths,ord("y")]-logits[torch.arange(len(rows)),lengths,ord("n")]
                    contrast=F.softplus(1.0-(margins[0::2]-margins[1::2])).mean()
                    _,rloss=parent(rx,ry)
                    total=ce+0.5*contrast+0.25*rloss+(0.5 if arm.endswith("factor") else 0.0)*factor
                    if not torch.isfinite(total): raise ValueError("nonfinite objective")
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(list(adapter.parameters())+list(aux.parameters()),1.0)
                    opt.step()
                    trace.append({"step":step+1,"ce":float(ce.detach()),"factor":float(factor.detach()),
                                  "contrast":float(contrast.detach()),"replay":float(rloss.detach())})
                    if (step+1)%80==0:
                        trace[-1]["dev"]=pair_stats(exam(parent,development))
                results={k:exam(parent,v) for k,v in test.items()}
                active_anchor=eval_loss(parent,protected,24,8,1366)
            finally:
                apply_handle.remove()
            disabled_anchor=eval_loss(parent,protected,24,8,1366)
            disabled_rows={k:exam(parent,v) for k,v in test.items()}
            if tensor_digest(parent)!=digest or disabled_anchor!=base_loss or disabled_rows!=base:
                raise ValueError("disabled route changed parent")
            if tensor_digest(adapter)==initial_adapter:
                raise ValueError("no adapter weight change")
            name=f"{seed}-{arm}"
            dest=out/(name+".pt")
            torch.save({"adapter":adapter.state_dict(),"aux":aux.state_dict(),"layer":layer,
                        "base_sha256":WEIGHTS,"rank":16,"promotion":False},dest)
            row={"seed":seed,"arm":arm,"cells":{k:pair_stats(v) for k,v in results.items()},
                 "protected_losses":sum(a["correct"] and not b["correct"] for k in test for a,b in zip(base[k],results[k])),
                 "active_anchor":active_anchor,"active_anchor_relative_change":active_anchor/base_loss-1,
                 "disabled_anchor":disabled_anchor,"disabled_exact":True,
                 "adapter_parameters":sum(p.numel() for p in adapter.parameters()),
                 "adapter_digest":tensor_digest(adapter),"checkpoint_sha256":sha(dest),
                 "dev80":trace[79]["dev"],"dev160":trace[159]["dev"],"dev240":trace[239]["dev"],
                 "seconds":time.monotonic()-started}
            write(out/(name+".json"),{"summary":row,"rows":results,"trace":trace})
            summary.append(row)
    comparisons=[]
    for seed in seeds:
        for layer in ("early","late"):
            c=next(r for r in summary if r["seed"]==seed and r["arm"]==layer+"_ce")
            a=next(r for r in summary if r["seed"]==seed and r["arm"]==layer+"_factor")
            gains={k:a["cells"][k]["correct"]-c["cells"][k]["correct"] for k in test}
            passed=all(a["cells"][k]["correct"]>=96 and a["cells"][k]["both_correct"]>=48 and gains[k]>=8 for k in test)
            passed=passed and a["active_anchor"]<=base_loss*1.0005 and a["protected_losses"]==0 and a["disabled_exact"]
            comparisons.append({"seed":seed,"layer":layer,"gains":gains,"pass":passed})
    if sha(checkpoint)!=WEIGHTS or tensor_digest(parent)!=digest: raise ValueError("parent mutated")
    passing=[layer for layer in ("early","late") if all(c["pass"] for c in comparisons if c["layer"]==layer)]
    write(out/"result.json",{"version":"R1.4D","status":"SHADOW_PASS" if passing else "SHADOW_FAIL",
         "baseline_anchor":base_loss,"baseline_cells":{k:pair_stats(v) for k,v in base.items()},
         "probes":probes,"forecast_layer":predicted,"runs":summary,"comparisons":comparisons,
         "passing_layers":passing,"parent_exact":True,"independent_custody":False,"native_admission":False,
         "new_score":None,"ego_tears":"LOCKED","paid_model_calls":0})


# R1.4E: learned positional object slots and a native full-vocabulary
# residual decoder. The parent remains frozen; labels are training-only.
def genesis_pairs(pool, templates, count, seed):
    rng=random.Random(seed)
    buckets={}
    for n in pool: buckets.setdefault(n//10,[]).append(n)
    hard=[v for v in buckets.values() if len(v)>=2]
    used=set(); result=[]
    for i in range(count):
        while True:
            a,b=sorted(rng.sample(rng.choice(hard) if i%4==0 else pool,2))
            if (a,b) not in used: break
        used.add((a,b))
        template,direction=templates[i%len(templates)]
        pair=[]
        for left,right in ((a,b),(b,a)):
            prompt=template.format(a=left,b=right)
            # Exact byte positions are supervision only, never decoder inputs.
            first=prompt.index(str(left)); second=prompt.index(str(right),first+4)
            pos=[first+1+j for j in range(4)]+[second+1+j for j in range(4)]
            relation=int(right>left)
            answer=relation if direction else 1-relation
            pair.append({"prompt":prompt,"answer":" yes" if answer else " no",
                         "digits":[int(c) for c in str(left)+str(right)],
                         "positions":pos,"relation":relation,"direction":direction,"key":[a,b]})
        result.append(sorted(pair,key=lambda r:r["answer"]!=" yes"))
    return flatten(result)

class GenesisSpecialist(torch.nn.Module):
    def __init__(self,width):
        super().__init__()
        self.position=torch.nn.Embedding(128,16)
        self.encoder=torch.nn.GRU(width+16,48,batch_first=True,bidirectional=True)
        self.roles=torch.nn.Linear(96,8)
        self.digits=torch.nn.Linear(96,10)
        self.relation=torch.nn.Sequential(torch.nn.Linear(768,64),torch.nn.GELU(),torch.nn.Linear(64,2))
        self.direction=torch.nn.Linear(96,2)
        self.context=torch.nn.Linear(768+96+4,96)
        self.decoder=torch.nn.GRU(width,96,batch_first=True)
        self.readout=torch.nn.Linear(96,258)
        torch.nn.init.zeros_(self.readout.weight)
        torch.nn.init.zeros_(self.readout.bias)
    def encode(self,embedding,lengths):
        p=self.position(torch.arange(embedding.shape[1]))[None,:,:].expand(len(lengths),-1,-1)
        packed=torch.nn.utils.rnn.pack_padded_sequence(torch.cat((embedding,p),-1),lengths.cpu(),batch_first=True,enforce_sorted=False)
        packed_h,_=self.encoder(packed)
        h,_=torch.nn.utils.rnn.pad_packed_sequence(packed_h,batch_first=True,total_length=embedding.shape[1])
        mask=torch.arange(h.shape[1])[None,:]<lengths[:,None]
        roles=self.roles(h).transpose(1,2).masked_fill(~mask[:,None,:],-1e4)
        slots=roles.softmax(-1)@h
        digits=self.digits(slots)
        relation=self.relation(slots.flatten(1))
        pooled=(h*mask[:,:,None]).sum(1)/lengths[:,None]
        direction=self.direction(pooled)
        ctx=torch.tanh(self.context(torch.cat((slots.flatten(1),pooled,relation,direction),-1)))
        return ctx,roles,digits,relation,direction
    def decode(self,embedding,ctx):
        h,_=self.decoder(embedding,ctx.unsqueeze(0))
        return self.readout(h)

def genesis_batch(parent,model,rows):
    x,lengths=prompt_batch(rows)
    answers=[ByteTokenizer.encode(r["answer"],eos=True) for r in rows]
    width=max(map(len,answers))
    decoder=torch.tensor([[ByteTokenizer.BOS]+a[:-1]+[0]*(width-len(a)) for a in answers])
    targets=torch.tensor([a+[-100]*(width-len(a)) for a in answers])
    seq=[ByteTokenizer.encode(r["prompt"],bos=True)+a[:-1] for r,a in zip(rows,answers)]
    maxlen=max(map(len,seq))
    if maxlen>128: raise ValueError("context overflow")
    full=torch.tensor([s+[0]*(maxlen-len(s)) for s in seq])
    with torch.no_grad():
        emb=parent.token(x)
        decemb=parent.token(decoder)
        raw,_=parent(full)
        idx=(lengths[:,None]-1+torch.arange(width)[None,:]).clamp(max=maxlen-1)
        base=raw[torch.arange(len(rows))[:,None],idx]
    ctx,roles,digits,relation,direction=model.encode(emb,lengths)
    logits=base+model.decode(decemb,ctx)
    return logits,targets,roles,digits,relation,direction

def genesis_losses(parent,model,rows):
    logits,targets,roles,digits,relation,direction=genesis_batch(parent,model,rows)
    d,r,q=diagnostic_labels(rows)
    p=torch.tensor([row["positions"] for row in rows])
    ce=F.cross_entropy(logits.reshape(-1,258),targets.reshape(-1))
    role=F.cross_entropy(roles.reshape(-1,roles.shape[-1]),p.flatten())
    digit=F.cross_entropy(digits.reshape(-1,10),d.flatten())
    rel=F.cross_entropy(relation,r)
    direct=F.cross_entropy(direction,q)
    return ce,role,digit,rel,direct

@torch.no_grad()
def genesis_exam(parent,model,rows):
    model.eval()
    result=[]
    for offset in range(0,len(rows),16):
        group=rows[offset:offset+16]
        x,lengths=prompt_batch(group)
        ctx,*_=model.encode(parent.token(x),lengths)
        prefixes=[ByteTokenizer.encode(r["prompt"],bos=True) for r in group]
        generated=[[] for _ in group]
        done=[False]*len(group)
        for _ in range(8):
            full=[p+g for p,g in zip(prefixes,generated)]
            lens=torch.tensor([len(s) for s in full])
            width=max(map(len,full))
            if width>128: raise ValueError("context overflow")
            fx=torch.tensor([s+[0]*(width-len(s)) for s in full])
            raw,_=parent(fx)
            ds=[[ByteTokenizer.BOS]+g for g in generated]
            dl=torch.tensor([len(s) for s in ds])
            dw=max(map(len,ds))
            dx=torch.tensor([s+[0]*(dw-len(s)) for s in ds])
            residual=model.decode(parent.token(dx),ctx)
            nxt=(raw[torch.arange(len(group)),lens-1]+residual[torch.arange(len(group)),dl-1]).argmax(-1)
            for i,t in enumerate(nxt.tolist()):
                if not done[i]:
                    generated[i].append(t)
                    done[i]=t==ByteTokenizer.EOS
            if all(done): break
        for r,g,eos in zip(group,generated,done):
            actual=ByteTokenizer.decode(g)
            result.append({"prompt":r["prompt"],"expected":r["answer"],"actual":actual,
                           "eos":eos,"correct":eos and actual.strip().lower()==r["answer"].strip()})
    return result

@torch.no_grad()
def genesis_readout(parent,model,rows):
    model.eval()
    allscores={"rows":len(rows),"role_correct":0,"digit_correct":0,"all_digits_correct":0,
               "relation_correct":0,"direction_correct":0}
    for offset in range(0,len(rows),32):
        batchrows=rows[offset:offset+32]
        x,lengths=prompt_batch(batchrows)
        _,roles,digits,rel,direction=model.encode(parent.token(x),lengths)
        d,r,q=diagnostic_labels(batchrows)
        p=torch.tensor([row["positions"] for row in batchrows])
        good=digits.argmax(-1)==d
        allscores["role_correct"]+=int((roles.argmax(-1)==p).sum())
        allscores["digit_correct"]+=int(good.sum())
        allscores["all_digits_correct"]+=int(good.all(-1).sum())
        allscores["relation_correct"]+=int((rel.argmax(-1)==r).sum())
        allscores["direction_correct"]+=int((direction.argmax(-1)==q).sum())
    return allscores

@torch.no_grad()
def genesis_anchor(parent,model,stream):
    # Matched next-byte probe at fixed 128-byte context ends; distinct from
    # historical full-sequence anchor. No anchor labels enter training.
    g=torch.Generator().manual_seed(1366)
    before=[]; after=[]
    for _ in range(24):
        x,y=batch_from(stream,8,128,g)
        logits,_=parent(x)
        base=logits[:,-1]
        before.append(float(F.cross_entropy(base,y[:,-1])))
        if model is not None:
            ctx,*_=model.encode(parent.token(x),torch.full((len(x),),128,dtype=torch.long))
            dx=torch.full((len(x),1),ByteTokenizer.BOS,dtype=torch.long)
            delta=model.decode(parent.token(dx),ctx)[:,0]
            after.append(float(F.cross_entropy(base+delta,y[:,-1])))
    return sum(before)/len(before),sum(after)/len(after) if after else None

def genesis(out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    root=pathlib.Path("janus_model")
    checkpoint=root/"checkpoints/promoted.pt"
    anchor=root/"eval/JANUS_ANCHOR_EVAL-v1.txt"
    receipt=root/"receipts/training-47861785077.json"
    if sha(checkpoint)!=WEIGHTS or sha(anchor)!=ANCHOR or git("hash-object",str(receipt))!=RECEIPT:
        raise ValueError("source identity mismatch")
    train_templates=(
        ("Q: Value was {a}, now {b}. Did it rise?\nJANUS:",1),
        ("Q: Error before {a}, after {b}. Did it fall?\nJANUS:",0),
        ("Q: Start {a}, end {b}. Is the end greater?\nJANUS:",1),
        ("Q: Initial {a}, final {b}. Is final smaller?\nJANUS:",0))
    held_templates=(
        ("Q: Earlier {a}; later {b}. Is later higher?\nJANUS:",1),
        ("Q: Previously {a}; currently {b}. Has it declined?\nJANUS:",0),
        ("Q: The amount went from {a} to {b}. Is the latter larger?\nJANUS:",1),
        ("Q: First {a}; second {b}. Is the second lower?\nJANUS:",0))
    pools=[[n for n in range(1000,7000) if n%5 in residues] for residues in ((0,1,2),(3,),(4,))]
    pools.append(list(range(7000,10000)))
    if any(set(a)&set(b) for i,a in enumerate(pools) for b in pools[i+1:]): raise ValueError("value leakage")
    train=genesis_pairs(pools[0],train_templates,384,1701)
    dev=genesis_pairs(pools[1],train_templates,48,1703)
    test={"new_values_wording":genesis_pairs(pools[2],held_templates,64,1705),
          "new_range_wording":genesis_pairs(pools[3],held_templates,64,1707)}
    seeds=(1723,1759)
    arms=("answer_only","joint_slots","staged_slots")
    steps=320
    parent,_=load_checkpoint(checkpoint,expected_sha256=WEIGHTS)
    parent.eval()
    for p in parent.parameters(): p.requires_grad_(False)
    parent_digest=tensor_digest(parent)
    protected=tokens(anchor)
    base={k:exam(parent,v) for k,v in test.items()}
    historic=eval_loss(parent,protected,24,8,1366)
    proxy,_=genesis_anchor(parent,None,protected)
    write(out/"contract.json",{"version":"R1.4E","source":BASE,"weights":WEIGHTS,
        "previous_run":47886328239,"previous_artifact":16088944964,
        "previous_artifact_digest":"f6a7ce28e44fc0b6715c33c5f4c2e84349e9c82034f4fe0a635a516ea38976b3",
        "previous_status":"SHADOW_FAIL","previous_parent_exact":True,
        "train":train,"dev":dev,"test":test,"seeds":seeds,"arms":arms,"steps_per_arm":steps,
        "forecast":"staged object roles should improve dev digit/position accuracy by step 80 and final pair accuracy; not calibrated",
        "gate":{"correct_per_cell":96,"both_correct_per_cell":48,"gain_over_control":8,
                "disabled_parent_exact":True,"active_next_byte_proxy_relative_max":0.0005},
        "scope":"synthetic four-digit relations; parent byte tokenizer retained; learned role attention, not a deterministic numeric parser; no independent custody"})
    write(out/"baseline.json",{"rows":base,"cells":{k:pair_stats(v) for k,v in base.items()},
                              "historical_anchor":historic,"next_byte_proxy":proxy,"tensor_digest":parent_digest})
    summary=[]
    for seed in seeds:
        for arm in arms:
            torch.manual_seed(seed)
            model=GenesisSpecialist(parent.config.d_model)
            initial=tensor_digest(model)
            opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0)
            rng=random.Random(seed)
            trace=[]
            started=time.monotonic()
            # Pair sampling remains matched for every arm.
            pairs=[train[i:i+2] for i in range(0,len(train),2)]
            for step in range(steps):
                model.train()
                rows=flatten(rng.sample(pairs,8))
                opt.zero_grad()
                ce,role,digit,rel,direct=genesis_losses(parent,model,rows)
                if arm=="answer_only": weights=(0.,0.,0.,0.)
                elif arm=="joint_slots": weights=(0.5,0.5,0.5,0.5)
                elif step<80: weights=(1.,1.,0.,0.)
                elif step<160: weights=(0.5,0.5,1.,1.)
                else: weights=(0.5,0.5,0.5,0.5)
                loss=ce+sum(w*v for w,v in zip(weights,(role,digit,rel,direct)))
                if not torch.isfinite(loss): raise ValueError("nonfinite objective")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                row={"step":step+1,"ce":float(ce.detach()),"role":float(role.detach()),"digit":float(digit.detach()),
                     "relation":float(rel.detach()),"direction":float(direct.detach())}
                if (step+1) in (80,160,320):
                    row["dev_readout"]=genesis_readout(parent,model,dev)
                    row["dev_generation"]=pair_stats(genesis_exam(parent,model,dev))
                    stage=out/(f"{seed}-{arm}-stage{step+1}.pt")
                    torch.save({"state":model.state_dict(),"base":WEIGHTS,"step":step+1,"arm":arm},stage)
                    row["stage_sha256"]=sha(stage)
                trace.append(row)
            if tensor_digest(model)==initial: raise ValueError("no specialist weight change")
            result={k:genesis_exam(parent,model,v) for k,v in test.items()}
            readout={k:genesis_readout(parent,model,v) for k,v in test.items()}
            before,active=genesis_anchor(parent,model,protected)
            if before!=proxy or tensor_digest(parent)!=parent_digest or eval_loss(parent,protected,24,8,1366)!=historic:
                raise ValueError("parent/proxy mismatch")
            if {k:exam(parent,v) for k,v in test.items()}!=base: raise ValueError("disabled output changed")
            name=f"{seed}-{arm}"
            row={"seed":seed,"arm":arm,"cells":{k:pair_stats(v) for k,v in result.items()},
                 "readout":readout,"dev80":trace[79],"dev160":trace[159],"dev320":trace[319],
                 "active_next_byte_proxy":active,"active_proxy_relative_change":active/proxy-1,
                 "parent_exact":True,"specialist_parameters":sum(p.numel() for p in model.parameters()),
                 "tensor_digest":tensor_digest(model),"seconds":time.monotonic()-started}
            write(out/(name+".json"),{"summary":row,"rows":result,"trace":trace})
            summary.append(row)
    comparisons=[]
    for seed in seeds:
        control=next(r for r in summary if r["seed"]==seed and r["arm"]=="answer_only")
        for arm in arms[1:]:
            a=next(r for r in summary if r["seed"]==seed and r["arm"]==arm)
            gains={k:a["cells"][k]["correct"]-control["cells"][k]["correct"] for k in test}
            passed=all(a["cells"][k]["correct"]>=96 and a["cells"][k]["both_correct"]>=48 and gains[k]>=8 for k in test)
            passed=passed and a["active_proxy_relative_change"]<=0.0005 and a["parent_exact"]
            comparisons.append({"seed":seed,"arm":arm,"gains":gains,"pass":passed})
    if sha(checkpoint)!=WEIGHTS or tensor_digest(parent)!=parent_digest: raise ValueError("parent changed")
    passing=[arm for arm in arms[1:] if all(c["pass"] for c in comparisons if c["arm"]==arm)]
    write(out/"result.json",{"version":"R1.4E","status":"SHADOW_PASS" if passing else "SHADOW_FAIL",
          "baseline_cells":{k:pair_stats(v) for k,v in base.items()},"historical_anchor":historic,
          "next_byte_proxy":proxy,"runs":summary,"comparisons":comparisons,"passing_arms":passing,
          "parent_exact":True,"independent_custody":False,"native_admission":False,
          "new_score":None,"ego_tears":"LOCKED","paid_model_calls":0})


# R1.4F: exact inheritance, learned semantic composition and learned routing.
# An intervention on the diagnostic heads is not counted as native success.
class BindingSpecialist(GenesisSpecialist):
    def __init__(self,width):
        super().__init__(width)
        self.binding=torch.nn.Sequential(torch.nn.Linear(4,32),torch.nn.GELU(),torch.nn.Linear(32,2))
        self.bind_context=torch.nn.Linear(2,96,bias=False)
        self.router=torch.nn.Sequential(torch.nn.Linear(width,32),torch.nn.GELU(),torch.nn.Linear(32,1))
        torch.nn.init.zeros_(self.bind_context.weight)
        self.routing=False
        self.last_binding=None
        self.last_route=None
    def encode(self,embedding,lengths):
        ctx,roles,digits,relation,direction=super().encode(embedding,lengths)
        binding=self.binding(torch.cat((relation.softmax(-1),direction.softmax(-1)),-1))
        self.last_binding=binding
        mask=torch.arange(embedding.shape[1])[None,:]<lengths[:,None]
        avg=(embedding*mask[:,:,None]).sum(1)/lengths[:,None]
        route=self.router(avg).squeeze(-1)
        self.last_route=route
        ctx=ctx+self.bind_context(binding.softmax(-1))
        gate=(route>=0).to(ctx.dtype) if self.routing else torch.ones_like(route)
        return torch.cat((ctx,gate[:,None]),-1),roles,digits,relation,direction
    def decode(self,embedding,ctx):
        return super().decode(embedding,ctx[:,:96])*ctx[:,96,None,None]

def binding_rows(pool,templates,count,seed,excluded):
    rng=random.Random(seed); used=set(excluded); result=[]
    buckets={}
    for n in pool: buckets.setdefault(n//10,[]).append(n)
    hard=[v for v in buckets.values() if len(v)>=2]
    for i in range(count):
        while True:
            a,b=sorted(rng.sample(rng.choice(hard) if i%4==0 else pool,2))
            if (a,b) not in used: break
        used.add((a,b))
        template,words=templates[i%len(templates)]
        for direction in (1,0):
            pair=[]
            for left,right in ((a,b),(b,a)):
                prompt=template.format(a=left,b=right,word=words[direction])
                first=prompt.index(str(left));second=prompt.index(str(right),first+4)
                relation=int(right>left)
                pair.append({"prompt":prompt,"answer":" yes" if relation==direction else " no",
                    "digits":[int(c) for c in str(left)+str(right)],
                    "positions":[first+1+j for j in range(4)]+[second+1+j for j in range(4)],
                    "relation":relation,"direction":direction,"key":[a,b]})
            result.extend(sorted(pair,key=lambda r:r["answer"]!=" yes"))
    return result,used

@torch.no_grad()
def binding_metrics(parent,model,rows):
    model.eval()
    counts={"rows":len(rows),"binding_correct":0,"route_on":0,"relation_correct":0,
            "direction_correct":0,"oracle_binding_correct":0}
    for off in range(0,len(rows),32):
        group=rows[off:off+32]
        x,lengths=prompt_batch(group)
        _,_,_,rel,direct=model.encode(parent.token(x),lengths)
        _,r,q=diagnostic_labels(group)
        y=torch.tensor([int(row["answer"]==" yes") for row in group])
        counts["binding_correct"]+=int((model.last_binding.argmax(-1)==y).sum())
        counts["route_on"]+=int((model.last_route>=0).sum())
        counts["relation_correct"]+=int((rel.argmax(-1)==r).sum())
        counts["direction_correct"]+=int((direct.argmax(-1)==q).sum())
        oracle=model.binding(torch.cat((F.one_hot(r,2),F.one_hot(q,2)),-1).float())
        counts["oracle_binding_correct"]+=int((oracle.argmax(-1)==y).sum())
    return counts

def binding_run(out,archive):
    import zipfile,io
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    expected_archive="a8d1417fa52941ea79f8a05558ffbae27eb3ce642ab678aef33ea0f9ea7b3e97"
    if archive is None or sha(archive)!=expected_archive:
        raise ValueError("exact R1.4E archive required; no fresh initialization fallback")
    seeds=(1723,1759)
    expected={1723:"19e40b9b4feb58a4da88fe3ac5761d28850f7bfcefc1c8b42f58ca187ce80c81",
              1759:"39d196c4653aa52e0f32b7af670dc1a7d80573c50ba61688b96fdce3b10f3d99"}
    inherited={}
    with zipfile.ZipFile(archive) as z:
        previous=json.loads(z.read("contract.json"))
        if previous["version"]!="R1.4E" or previous["weights"]!=WEIGHTS: raise ValueError("wrong predecessor")
        for seed in seeds:
            raw=z.read(f"{seed}-staged_slots-stage320.pt")
            if hashlib.sha256(raw).hexdigest()!=expected[seed]: raise ValueError("stage digest mismatch")
            obj=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
            if obj["base"]!=WEIGHTS or obj["step"]!=320 or obj["arm"]!="staged_slots": raise ValueError("stage metadata mismatch")
            inherited[seed]=obj["state"]
    oldrows=previous["train"]+previous["dev"]+flatten(list(previous["test"].values()))
    oldkeys={tuple(r["key"]) for r in oldrows}
    oldvalues={n for k in oldkeys for n in k}
    train_templates=(
        ("Q: Value {a} became {b}. Did it {word}?\nJANUS:",("fall","rise")),
        ("Q: From {a} to {b}, did the amount {word}?\nJANUS:",("decrease","increase")),
        ("Q: First {a}, then {b}. Is the latter {word}?\nJANUS:",("lower","higher")),
        ("Q: Start {a}, end {b}. Is the end {word}?\nJANUS:",("smaller","larger")))
    test_templates=(
        ("Q: Before {a}; afterward {b}. Is the new value {word}?\nJANUS:",("lower","higher")),
        ("Q: The amount moved from {a} to {b}. Did it {word}?\nJANUS:",("decrease","increase")),
        ("Q: Old reading {a}, current reading {b}: did it {word}?\nJANUS:",("fall","rise")),
        ("Q: Initial reading {a}; final reading {b}. Is final {word}?\nJANUS:",("smaller","larger")))
    pool=[n for n in range(1000,7000) if n not in oldvalues]
    novel=[n for n in range(7000,10000) if n not in oldvalues]
    train,used=binding_rows([n for n in pool if n%5<3],train_templates,384,1801,oldkeys)
    dev,used=binding_rows([n for n in pool if n%5==3],train_templates,32,1803,used)
    test_a,used=binding_rows([n for n in pool if n%5==4],test_templates,64,1805,used)
    test_b,used=binding_rows(novel,test_templates,64,1807,used)
    test={"new_values_wording":test_a,"new_range_wording":test_b}
    sets=[{n for r in rs for n in r["key"]} for rs in (train,dev,test_a,test_b)]
    if any(a&b for i,a in enumerate(sets) for b in sets[i+1:]) or any(a&oldvalues for a in sets):
        raise ValueError("value leakage")
    root=pathlib.Path("janus_model")
    checkpoint=root/"checkpoints/promoted.pt";anchor=root/"eval/JANUS_ANCHOR_EVAL-v1.txt"
    receipt=root/"receipts/training-47861785077.json"
    if sha(checkpoint)!=WEIGHTS or sha(anchor)!=ANCHOR or git("hash-object",str(receipt))!=RECEIPT: raise ValueError("base mismatch")
    parent,_=load_checkpoint(checkpoint,expected_sha256=WEIGHTS);parent.eval()
    for p in parent.parameters():p.requires_grad_(False)
    digest=tensor_digest(parent);protected=tokens(anchor);replay=tokens(receipt)
    historic=eval_loss(parent,protected,24,8,1366);proxy,_=genesis_anchor(parent,None,protected)
    baseline={k:exam(parent,v) for k,v in test.items()}
    arms=("continued_control","binding")
    steps=240
    write(out/"contract.json",{"version":"R1.4F","archive":expected_archive,"stage_digests":expected,
      "train":train,"dev":dev,"test":test,"seeds":seeds,"arms":arms,"steps":steps,
      "forecast":"binding should improve dev head and counterfactual pair accuracy over continued control at same seed; not calibrated",
      "gate":{"min_correct":192,"min_both_pairs":96,"min_gain":16,"proxy_relative_max":0.0005,"min_route_recall":0.95},
      "limitations":"known comparison words, novel wording and values; explicit learned route; oracle diagnostic only; no independent custody"})
    summary=[]
    for seed in seeds:
        original=GenesisSpecialist(parent.config.d_model);original.load_state_dict(inherited[seed],strict=True)
        predecessor={k:pair_stats(genesis_exam(parent,original,v)) for k,v in test.items()}
        for arm in arms:
            torch.manual_seed(seed)
            model=BindingSpecialist(parent.config.d_model)
            missing,unexpected=model.load_state_dict(inherited[seed],strict=False)
            if unexpected or not missing or any(not n.startswith(("binding.","bind_context.","router.")) for n in missing):
                raise ValueError("inherited tensor mismatch")
            if any(not torch.equal(model.state_dict()[k],v) for k,v in inherited[seed].items()): raise ValueError("inheritance failure")
            initial=tensor_digest(model)
            opt=torch.optim.AdamW(model.parameters(),lr=0.0005,weight_decay=0)
            rng=random.Random(seed);g=torch.Generator().manual_seed(seed)
            groups=[train[i:i+4] for i in range(0,len(train),4)]
            trace=[]
            for step in range(steps):
                model.train();model.routing=False
                rows=flatten(rng.sample(groups,4))
                opt.zero_grad()
                logits,targets,roles,digits,rel,direct=genesis_batch(parent,model,rows)
                route=model.last_route;binding=model.last_binding
                d,r,q=diagnostic_labels(rows);p=torch.tensor([row["positions"] for row in rows])
                y=torch.tensor([int(row["answer"]==" yes") for row in rows])
                ce=F.cross_entropy(logits.reshape(-1,258),targets.reshape(-1))
                aux=F.cross_entropy(roles.reshape(-1,roles.shape[-1]),p.flatten())+F.cross_entropy(digits.reshape(-1,10),d.flatten())+F.cross_entropy(rel,r)+F.cross_entropy(direct,q)
                bind=F.cross_entropy(binding,y)
                # Every question quartet changes both order and requested direction.
                margin=binding[:,1]-binding[:,0]
                cf=F.softplus(1-(margin[0::2]-margin[1::2])).mean()
                rx,ry=batch_from(replay,8,128,g)
                # Also train on short random receipt prefixes, not just length 128.
                length=24+(step%73)
                rx=rx[:,:length]
                with torch.no_grad(): emb=parent.token(rx)
                neg=model.router(emb.mean(1)).squeeze(-1)
                route_loss=F.binary_cross_entropy_with_logits(route,torch.ones_like(route))+F.binary_cross_entropy_with_logits(neg,torch.zeros_like(neg))
                total=ce+0.5*aux+route_loss+(bind+0.5*cf if arm=="binding" else 0.)
                if not torch.isfinite(total): raise ValueError("nonfinite objective")
                total.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                entry={"step":step+1,"ce":float(ce.detach()),"aux":float(aux.detach()),"binding":float(bind.detach()),"route":float(route_loss.detach())}
                if step+1 in (80,160,240):
                    model.routing=True
                    entry["dev"]=pair_stats(genesis_exam(parent,model,dev))
                    entry["dev_heads"]=binding_metrics(parent,model,dev)
                trace.append(entry)
            model.routing=False
            forced={k:pair_stats(genesis_exam(parent,model,v)) for k,v in test.items()}
            model.routing=True
            results={k:genesis_exam(parent,model,v) for k,v in test.items()}
            heads={k:binding_metrics(parent,model,v) for k,v in test.items()}
            before,active=genesis_anchor(parent,model,protected)
            if before!=proxy or tensor_digest(parent)!=digest or eval_loss(parent,protected,24,8,1366)!=historic or {k:exam(parent,v) for k,v in test.items()}!=baseline:
                raise ValueError("protected parent changed")
            if tensor_digest(model)==initial: raise ValueError("no trained change")
            name=f"{seed}-{arm}";dest=out/(name+".pt")
            torch.save({"state":model.state_dict(),"base":WEIGHTS,"inherited_sha":expected[seed],"routing":True,"promotion":False},dest)
            quartet={k:sum(all(row["correct"] for row in v[i:i+4]) for i in range(0,len(v),4)) for k,v in results.items()}
            row={"seed":seed,"arm":arm,"predecessor":predecessor,"cells":{k:pair_stats(v) for k,v in results.items()},
                 "forced_cells":forced,"heads":heads,"quartets_correct":quartet,
                 "active_proxy_relative_change":active/proxy-1,"parent_exact":True,
                 "inherited_sha":expected[seed],"checkpoint_sha256":sha(dest),
                 "dev80":trace[79],"dev160":trace[159],"dev240":trace[239]}
            write(out/(name+".json"),{"summary":row,"rows":results,"trace":trace});summary.append(row)
    comparisons=[]
    for seed in seeds:
        c,b=[r for r in summary if r["seed"]==seed]
        gains={k:b["cells"][k]["correct"]-c["cells"][k]["correct"] for k in test}
        passed=all(b["cells"][k]["correct"]>=192 and b["cells"][k]["both_correct"]>=96 and gains[k]>=16 and b["heads"][k]["route_on"]>=244 for k in test)
        passed=passed and b["active_proxy_relative_change"]<=0.0005 and b["parent_exact"]
        comparisons.append({"seed":seed,"gains":gains,"pass":passed})
    if sha(checkpoint)!=WEIGHTS or tensor_digest(parent)!=digest:raise ValueError("parent changed")
    write(out/"result.json",{"version":"R1.4F","status":"SHADOW_PASS" if all(c["pass"] for c in comparisons) else "SHADOW_FAIL",
      "baseline_cells":{k:pair_stats(v) for k,v in baseline.items()},"historical_anchor":historic,"next_byte_proxy":proxy,
      "runs":summary,"comparisons":comparisons,"parent_exact":True,"independent_custody":False,
      "native_admission":False,"new_score":None,"ego_tears":"LOCKED","paid_model_calls":0})


# R1.4G: preserve R1.4F binding and object encoder exactly. Learn corrections
# from byte embeddings and object slots, with no numeric parser at inference.
class IntentSpecialist(BindingSpecialist):
    def __init__(self,width):
        super().__init__(width)
        self.intent_encoder=torch.nn.GRU(width,48,batch_first=True,bidirectional=True)
        self.intent_attention=torch.nn.Linear(96,1)
        self.intent_delta=torch.nn.Linear(96,2)
        self.relation_delta=torch.nn.Sequential(torch.nn.Linear(80,64),torch.nn.GELU(),torch.nn.Linear(64,2))
        self.semantic_delta=torch.nn.Linear(4,96,bias=False)
        for layer in (self.intent_delta,self.relation_delta[-1],self.semantic_delta):
            torch.nn.init.zeros_(layer.weight)
            if layer.bias is not None:torch.nn.init.zeros_(layer.bias)
    def encode(self,embedding,lengths):
        ctx,roles,digits,oldrel,oldintent=GenesisSpecialist.encode(self,embedding,lengths)
        packed=torch.nn.utils.rnn.pack_padded_sequence(embedding,lengths.cpu(),batch_first=True,enforce_sorted=False)
        h,_=self.intent_encoder(packed)
        h,_=torch.nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=embedding.shape[1])
        mask=torch.arange(h.shape[1])[None,:]<lengths[:,None]
        att=self.intent_attention(h).squeeze(-1).masked_fill(~mask,-1e4).softmax(-1)
        intent=oldintent+self.intent_delta((att[:,:,None]*h).sum(1))
        relation=oldrel+self.relation_delta(digits.softmax(-1).flatten(1))
        binding=self.binding(torch.cat((relation.softmax(-1),intent.softmax(-1)),-1))
        self.last_binding=binding
        avg=(embedding*mask[:,:,None]).sum(1)/lengths[:,None]
        route=self.router(avg).squeeze(-1)
        self.last_route=route
        ctx=ctx+self.bind_context(binding.softmax(-1))+self.semantic_delta(torch.cat((relation.softmax(-1),intent.softmax(-1)),-1))
        gate=(route>=0).to(ctx.dtype) if self.routing else torch.ones_like(route)
        return torch.cat((ctx,gate[:,None]),-1),roles,digits,relation,intent

def intent_run(out,archive):
    import zipfile,io
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    expected_archive="b24c82fc5c452a9b6f6e0adb902f325dadf147609ea19c39176a3be6d3170d9c"
    expected={1723:"9f2f10a5022abe839df7d6f8356d9136ba2a843644164ad790885092861f23fe",
              1759:"60f9cc226104ca9507982300927a734b6537a216bc378fda019018dc56ce86fa"}
    if archive is None or sha(archive)!=expected_archive:raise ValueError("exact R1.4F archive required")
    inherited={}
    with zipfile.ZipFile(archive) as z:
        previous=json.loads(z.read("contract.json"))
        if previous["version"]!="R1.4F":raise ValueError("wrong predecessor")
        for seed,digest in expected.items():
            raw=z.read(f"{seed}-binding.pt")
            if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError("predecessor digest mismatch")
            obj=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
            if obj["base"]!=WEIGHTS or obj["promotion"] is not False:raise ValueError("predecessor metadata mismatch")
            inherited[seed]=obj["state"]
    oldrows=previous["train"]+previous["dev"]+flatten(list(previous["test"].values()))
    # Reconstruct R1.4E value sets from the exact historical generator and seeds;
    # the wording does not affect its sampling. No historical test value is trained.
    pools=[[n for n in range(1000,7000) if n%5 in residues] for residues in ((0,1,2),(3,),(4,))]
    pools.append(list(range(7000,10000)))
    for pool,count,seed in zip(pools,(384,48,64,64),(1701,1703,1705,1707)):
        oldrows+=genesis_pairs(pool,(("Q: {a} to {b}. Did it rise?\nJANUS:",1),),count,seed)
    oldvalues={n for row in oldrows for n in row["key"]}
    train_templates=(
      ("Q: Reading {a} became {b}. Did it {word}?\nJANUS:",("fall","rise")),
      ("Q: First {a}, then {b}. Is the latter {word}?\nJANUS:",("lower","higher")),
      ("Q: Change from {a} to {b}. Did it {word}?\nJANUS:",("decrease","increase")),
      ("Q: Start {a}; end {b}. Is end {word}?\nJANUS:",("smaller","larger")),
      ("Q: Did the amount {word}, from {a} to {b}?\nJANUS:",("fall","rise")),
      ("Q: Is the result {word}? Before {a}, after {b}.\nJANUS:",("lower","higher")),
      ("Q: Did it {word}? Old value {a}, new value {b}.\nJANUS:",("decrease","increase")),
      ("Q: Is final {word}? Initial {a}, final {b}.\nJANUS:",("smaller","larger")))
    held_templates=(
      ("Q: Compared with {a}, the new reading is {b}. Did it {word}?\nJANUS:",("fall","rise")),
      ("Q: Earlier {a}; currently {b}. Is current {word}?\nJANUS:",("lower","higher")),
      ("Q: Was there a change from {a} to {b}: did it {word}?\nJANUS:",("decrease","increase")),
      ("Q: Reading moved from {a} to {b}. Is the second {word}?\nJANUS:",("smaller","larger")))
    lexical_templates=(
      ("Q: Earlier {a}, now {b}. Did it {word}?\nJANUS:",("descend","ascend")),
      ("Q: Old reading {a}; new reading {b}. Is the latter {word}?\nJANUS:",("reduced","elevated")),
      ("Q: From {a} to {b}, did the amount {word}?\nJANUS:",("shrink","grow")),
      ("Q: Initially {a}, finally {b}. Did the reading {word}?\nJANUS:",("drop","climb")))
    lower=[n for n in range(1000,7000) if n not in oldvalues]
    upper=[n for n in range(7000,10000) if n not in oldvalues]
    # All datasets are disjoint by individual numeric value, not merely by pair.
    train,used=binding_rows([n for n in lower if n%5<3],train_templates,384,1901,set())
    dev,used=binding_rows([n for n in lower if n%5==3],train_templates,32,1903,used)
    t1,used=binding_rows([n for n in lower if n%5==4 and n<4000],held_templates,64,1905,used)
    t2,used=binding_rows(upper,held_templates,64,1907,used)
    t3,used=binding_rows([n for n in lower if n%5==4 and n>=4000],lexical_templates,64,1909,used)
    test={"new_wording":t1,"new_range":t2,"unseen_synonyms":t3}
    sets=[{n for row in rows for n in row["key"]} for rows in (train,dev,t1,t2,t3)]
    if any(a&b for i,a in enumerate(sets) for b in sets[i+1:]) or any(a&oldvalues for a in sets):raise ValueError("value leakage")
    root=pathlib.Path("janus_model")
    checkpoint=root/"checkpoints/promoted.pt";anchor=root/"eval/JANUS_ANCHOR_EVAL-v1.txt";receipt=root/"receipts/training-47861785077.json"
    if sha(checkpoint)!=WEIGHTS or sha(anchor)!=ANCHOR or git("hash-object",str(receipt))!=RECEIPT:raise ValueError("base mismatch")
    parent,_=load_checkpoint(checkpoint,expected_sha256=WEIGHTS);parent.eval()
    for p in parent.parameters():p.requires_grad_(False)
    parent_digest=tensor_digest(parent);protected=tokens(anchor);replay=tokens(receipt)
    historic=eval_loss(parent,protected,24,8,1366);proxy,_=genesis_anchor(parent,None,protected)
    base={k:exam(parent,v) for k,v in test.items()}
    arms=("continued_control","intent_abstraction");steps=240
    write(out/"contract.json",{"version":"R1.4G","previous_run":47890234964,"previous_artifact":16090912608,
      "archive_sha256":expected_archive,"checkpoint_sha256":expected,"weights":WEIGHTS,
      "train":train,"dev":dev,"test":test,"excluded_historical_values":len(oldvalues),"arms":arms,"steps":steps,
      "forecast":"at step80 compare dev intention accuracy; predict final advantage only if >=8/128 ahead; all arms finish matched budget",
      "gate":{"min_correct_per_cell":192,"min_pairs":96,"min_gain":16,"min_route_on":244,
              "active_proxy_relative_max":0.0005,"oracle_binding_exact":True},
      "scope":"four-digit comparisons; lexical holdout from E/F/G supervised data, not proof of words absent in original base; no independent custody"})
    summary=[]
    for seed in expected:
        original=BindingSpecialist(parent.config.d_model);original.load_state_dict(inherited[seed],strict=True);original.routing=True
        predecessor={k:pair_stats(genesis_exam(parent,original,v)) for k,v in test.items()}
        for arm in arms:
            torch.manual_seed(seed)
            model=IntentSpecialist(parent.config.d_model)
            missing,unexpected=model.load_state_dict(inherited[seed],strict=False)
            newprefix=("intent_encoder.","intent_attention.","intent_delta.","relation_delta.","semantic_delta.")
            if unexpected or not missing or any(not n.startswith(newprefix) for n in missing):raise ValueError("inheritance mismatch")
            if any(not torch.equal(model.state_dict()[k],v) for k,v in inherited[seed].items()):raise ValueError("inherited tensor mismatch")
            # Preserve original object representations and the learned truth composition.
            activeprefix=newprefix+("bind_context.","decoder.","readout.","router.")
            for n,p in model.named_parameters():p.requires_grad_(n.startswith(activeprefix))
            frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
            active=[p for p in model.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(active,lr=0.0007,weight_decay=0)
            rng=random.Random(seed);g=torch.Generator().manual_seed(seed)
            groups=[train[i:i+4] for i in range(0,len(train),4)]
            trace=[];initial=tensor_digest(model)
            for step in range(steps):
                model.train();model.routing=False
                rows=flatten(rng.sample(groups,4));opt.zero_grad()
                logits,targets,roles,digits,rel,intent=genesis_batch(parent,model,rows)
                route=model.last_route;binding=model.last_binding
                _,r,q=diagnostic_labels(rows)
                y=torch.tensor([int(row["answer"]==" yes") for row in rows])
                ce=F.cross_entropy(logits.reshape(-1,258),targets.reshape(-1))
                qloss=F.cross_entropy(intent,q);rloss=F.cross_entropy(rel,r);bloss=F.cross_entropy(binding,y)
                # Contrast all four order/intention variants; CE still drives native bytes.
                bmargin=binding[:,1]-binding[:,0]
                counter=F.softplus(1-(bmargin[0::2]-bmargin[1::2])).mean()
                rx,ry=batch_from(replay,8,128,g)
                length=24+step%73;rx=rx[:,:length]
                with torch.no_grad():emb=parent.token(rx)
                neg=model.router(emb.mean(1)).squeeze(-1)
                route_loss=F.binary_cross_entropy_with_logits(route,torch.ones_like(route))+F.binary_cross_entropy_with_logits(neg,torch.zeros_like(neg))
                # Penalize false activation of inherited specialist on non-target text
                # using a soft training proxy; held anchor is evaluation-only.
                with torch.no_grad():raw,_=parent(rx)
                nctx,*_=model.encode(emb,torch.full((len(rx),),length,dtype=torch.long))
                dx=torch.full((len(rx),1),ByteTokenizer.BOS,dtype=torch.long)
                residual=model.decode(parent.token(dx),nctx)[:,0]*neg.sigmoid()[:,None]
                kl=F.kl_div(F.log_softmax(raw[:,-1]+residual,-1),F.softmax(raw[:,-1],-1),reduction="batchmean")
                total=ce+route_loss+kl+(qloss+rloss+bloss+0.5*counter if arm=="intent_abstraction" else 0.)
                if not torch.isfinite(total):raise ValueError("nonfinite objective")
                total.backward();torch.nn.utils.clip_grad_norm_(active,1.);opt.step()
                entry={"step":step+1,"ce":float(ce.detach()),"intent":float(qloss.detach()),"relation":float(rloss.detach()),"binding":float(bloss.detach()),"replay_kl":float(kl.detach())}
                if step+1 in (80,160,240):
                    model.routing=True
                    entry["dev"]=pair_stats(genesis_exam(parent,model,dev))
                    entry["heads"]=binding_metrics(parent,model,dev)
                    torch.save({"state":model.state_dict(),"base":WEIGHTS,"inherited_sha":expected[seed],"step":step+1},out/(f"{seed}-{arm}-stage{step+1}.pt"))
                trace.append(entry)
            if any(not torch.equal(p,frozen[n]) for n,p in model.named_parameters() if n in frozen):raise ValueError("frozen representation changed")
            if tensor_digest(model)==initial:raise ValueError("no trained change")
            model.routing=False
            forced={k:pair_stats(genesis_exam(parent,model,v)) for k,v in test.items()}
            model.routing=True
            rows={k:genesis_exam(parent,model,v) for k,v in test.items()}
            heads={k:binding_metrics(parent,model,v) for k,v in test.items()}
            before,after=genesis_anchor(parent,model,protected)
            if before!=proxy or tensor_digest(parent)!=parent_digest or eval_loss(parent,protected,24,8,1366)!=historic or {k:exam(parent,v) for k,v in test.items()}!=base:raise ValueError("protected parent changed")
            # Explicit route false-positive test on held anchor prefixes.
            g2=torch.Generator().manual_seed(1999);fp=0;nneg=0
            with torch.no_grad():
                for batch_index in range(24):
                    x,_targets=batch_from(protected,8,128,g2)
                    length=24+(batch_index*3)%73;x=x[:,:length]
                    model.encode(parent.token(x),torch.full((len(x),),length,dtype=torch.long))
                    fp+=int((model.last_route>=0).sum());nneg+=len(x)
            name=f"{seed}-{arm}";dest=out/(name+".pt")
            torch.save({"state":model.state_dict(),"base":WEIGHTS,"inherited_sha":expected[seed],"routing":True,"promotion":False},dest)
            row={"seed":seed,"arm":arm,"predecessor":predecessor,"cells":{k:pair_stats(v) for k,v in rows.items()},
                 "forced_cells":forced,"heads":heads,"quartets_correct":{k:sum(all(r["correct"] for r in v[i:i+4]) for i in range(0,len(v),4)) for k,v in rows.items()},
                 "active_proxy_relative_change":after/proxy-1,"route_false_positives":fp,"route_negative_total":nneg,
                 "parent_exact":True,"frozen_binding_and_objects_exact":True,"trainable_parameters":sum(p.numel() for p in active),
                 "checkpoint_sha256":sha(dest),"inherited_sha":expected[seed],"dev80":trace[79],"dev160":trace[159],"dev240":trace[239]}
            write(out/(name+".json"),{"summary":row,"rows":rows,"trace":trace});summary.append(row)
    comparisons=[]
    for seed in expected:
        c,a=[r for r in summary if r["seed"]==seed]
        gains={k:a["cells"][k]["correct"]-c["cells"][k]["correct"] for k in test}
        forecast=a["dev80"]["heads"]["direction_correct"]-c["dev80"]["heads"]["direction_correct"]>=8
        passed=all(a["cells"][k]["correct"]>=192 and a["cells"][k]["both_correct"]>=96 and gains[k]>=16 and a["heads"][k]["route_on"]>=244 and a["heads"][k]["oracle_binding_correct"]==256 for k in test)
        passed=passed and a["active_proxy_relative_change"]<=0.0005 and a["route_false_positives"]<=9
        comparisons.append({"seed":seed,"gains":gains,"forecast_advantage":forecast,"observed_advantage":all(v>0 for v in gains.values()),"pass":passed})
    if sha(checkpoint)!=WEIGHTS or tensor_digest(parent)!=parent_digest:raise ValueError("parent changed")
    write(out/"result.json",{"version":"R1.4G","status":"SHADOW_PASS" if all(c["pass"] for c in comparisons) else "SHADOW_FAIL",
      "baseline_cells":{k:pair_stats(v) for k,v in base.items()},"historical_anchor":historic,"next_byte_proxy":proxy,
      "runs":summary,"comparisons":comparisons,"parent_exact":True,"independent_custody":False,
      "native_admission":False,"new_score":None,"ego_tears":"LOCKED","paid_model_calls":0})


# R1.4H: intervention is diagnostic/training only. Natural inference never
# receives labels. Compare identical architectures and matched optimizer steps.
class CausalSpecialist(IntentSpecialist):
    def __init__(self,width):
        super().__init__(width)
        self.causal_bridge=torch.nn.Sequential(torch.nn.Linear(2,96),torch.nn.Tanh(),torch.nn.Linear(96,96))
        self.route_delta=torch.nn.Sequential(torch.nn.Linear(96,32),torch.nn.GELU(),torch.nn.Linear(32,1))
        torch.nn.init.zeros_(self.route_delta[-1].weight)
        torch.nn.init.zeros_(self.route_delta[-1].bias)
        self.intervention=None
    def encode(self,embedding,lengths):
        inherited,*parts=super().encode(embedding,lengths)
        # A bottleneck by construction for the specialist decoder. Base logits
        # still depend on the prompt; interventions test actual output effects.
        probs=self.last_binding.softmax(-1)
        if self.intervention=="flip":probs=probs.flip(-1)
        elif self.intervention=="neutral":probs=torch.full_like(probs,0.5)
        elif isinstance(self.intervention,torch.Tensor):probs=self.intervention
        route=self.last_route+self.route_delta(inherited[:,:96]).squeeze(-1)
        self.last_route=route
        gate=(route>=0).to(probs.dtype) if self.routing else torch.ones_like(route)
        return torch.cat((self.causal_bridge(probs),gate[:,None]),-1),*parts

def causal_labels(rows):
    return torch.tensor([int(r["answer"]==" yes") for r in rows])

@torch.no_grad()
def causal_interventions(parent,model,rows,legacy=False):
    model.routing=False
    natural=[];flipped=[];neutral=[];oracle=[]
    for offset in range(0,len(rows),16):
        group=rows[offset:offset+16]
        labels=F.one_hot(causal_labels(group),2).float()
        natural.extend(genesis_exam(parent,model,group))
        for name,target in (("flip",flipped),("neutral",neutral),("oracle",oracle)):
            if legacy:
                def intervene(m,i,o):
                    if name=="flip":return o.flip(-1)
                    if name=="neutral":return torch.zeros_like(o)
                    return (labels*2-1)*12
                handle=model.binding.register_forward_hook(intervene)
                try:target.extend(genesis_exam(parent,model,group))
                finally:handle.remove()
            else:
                model.intervention=labels if name=="oracle" else name
                try:target.extend(genesis_exam(parent,model,group))
                finally:model.intervention=None
    def binary(row):return row["actual"].strip().lower() in ("yes","no") and row["eos"]
    swaps=sum(binary(a) and binary(b) and a["actual"].strip().lower()!=b["actual"].strip().lower() for a,b in zip(natural,flipped))
    responsive=sum(a["correct"] and binary(b) and not b["correct"] for a,b in zip(natural,flipped))
    correct=sum(a["correct"] for a in natural)
    return {"natural":pair_stats(natural),"flip":pair_stats(flipped),"neutral":pair_stats(neutral),
            "oracle":pair_stats(oracle),"binary_swaps":swaps,"correct_natural_then_opposite":responsive,
            "correct_natural":correct,"total":len(rows),
            "rows":{"natural":natural,"flip":flipped,"neutral":neutral,"oracle":oracle}}

def causal_negative(parent,model,prompts):
    x,lengths=prompt_batch([{"prompt":s} for s in prompts])
    with torch.no_grad():emb=parent.token(x)
    model.encode(emb,lengths)
    return model.last_route

def causal_run(out,archive):
    import zipfile,io
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    expected_archive="4d7657c2410459ed42af844971ce32b04d4bebbbaab88f908e74fa245592a199"
    expected={1723:"452fef6112bf1c08750b717c4a2003246cb42d5f7febb2bf29f566a5cd14e1d0",
              1759:"bf104ffca1653fcc434189ee9e1cf50cfbc611f1817527bc15edd68b0130d5a8"}
    if archive is None or sha(archive)!=expected_archive:raise ValueError("exact R1.4G archive required")
    inherited={}
    with zipfile.ZipFile(archive) as z:
        previous=json.loads(z.read("contract.json"))
        if previous["version"]!="R1.4G" or previous["weights"]!=WEIGHTS:raise ValueError("wrong predecessor")
        for seed,digest in expected.items():
            raw=z.read(f"{seed}-intent_abstraction.pt")
            if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError("predecessor digest mismatch")
            obj=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
            if obj["base"]!=WEIGHTS or obj["promotion"] is not False:raise ValueError("predecessor metadata mismatch")
            inherited[seed]=obj["state"]
    # Reconstruct historical E/F numeric partitions using their exact sampling
    # routines. Template wording does not enter the RNG.
    dummy=(("Q: {a} to {b}. Did it rise?\nJANUS:",1),)
    dummy_binding=(("Q: {a} to {b}. Did it {word}?\nJANUS:",("fall","rise")),)
    pools=[[n for n in range(1000,7000) if n%5 in residues] for residues in ((0,1,2),(3,),(4,))]
    pools.append(list(range(7000,10000)))
    erows=[]
    for pool,count,seed in zip(pools,(384,48,64,64),(1701,1703,1705,1707)):
        erows+=genesis_pairs(pool,dummy,count,seed)
    ekeys={tuple(row["key"]) for row in erows};evalues={n for k in ekeys for n in k}
    pool=[n for n in range(1000,7000) if n not in evalues]
    upper=[n for n in range(7000,10000) if n not in evalues]
    frows=[];used=ekeys
    for p,count,seed in (([n for n in pool if n%5<3],384,1801),([n for n in pool if n%5==3],32,1803),
                         ([n for n in pool if n%5==4],64,1805),(upper,64,1807)):
        rows,used=binding_rows(p,dummy_binding,count,seed,used);frows+=rows
    grows=previous["train"]+previous["dev"]+flatten(list(previous["test"].values()))
    oldvalues={n for row in erows+frows+grows for n in row["key"]}
    templates=(
       ("Q: Reading {a} became {b}. Did it {word}?\nJANUS:",("fall","rise")),
       ("Q: First {a}, then {b}. Is the latter {word}?\nJANUS:",("lower","higher")),
       ("Q: Change from {a} to {b}. Did it {word}?\nJANUS:",("decrease","increase")),
       ("Q: Start {a}; end {b}. Is end {word}?\nJANUS:",("smaller","larger")),
       ("Q: Did the amount {word}, from {a} to {b}?\nJANUS:",("descend","ascend")),
       ("Q: Is the result {word}? Before {a}, after {b}.\nJANUS:",("reduced","elevated")),
       ("Q: Did it {word}? Old value {a}, new value {b}.\nJANUS:",("shrink","grow")),
       ("Q: Reading from {a} to {b}: did it {word}?\nJANUS:",("drop","climb")))
    held=(
       ("Q: Previously {a}, currently {b}. Did the reading {word}?\nJANUS:",("fall","rise")),
       ("Q: Compared with {a}, current value {b}: is it {word}?\nJANUS:",("lower","higher")),
       ("Q: Formerly {a}; now {b}. Did the value {word}?\nJANUS:",("shrink","grow")),
       ("Q: Earlier reading {a}; later reading {b}. Did it {word}?\nJANUS:",("drop","climb")))
    lexical=(
       ("Q: Previous amount {a}, present amount {b}. Did it {word}?\nJANUS:",("diminish","expand")),
       ("Q: The amount moved from {a} to {b}. Did it {word}?\nJANUS:",("contract","swell")),
       ("Q: Before {a}, after {b}. Did the reading {word}?\nJANUS:",("sink","mount")),
       ("Q: Start {a}, finish {b}. Is the latter {word}?\nJANUS:",("less","greater")))
    lower=[n for n in range(1000,7000) if n not in oldvalues]
    upper=[n for n in range(7000,10000) if n not in oldvalues]
    train,used=binding_rows([n for n in lower if n%5<3],templates,384,2001,set())
    dev,used=binding_rows([n for n in lower if n%5==3],templates,32,2003,used)
    t1,used=binding_rows([n for n in lower if n%5==4 and n<4000],held,64,2005,used)
    t2,used=binding_rows(upper,held,64,2007,used)
    t3,used=binding_rows([n for n in lower if n%5==4 and n>=4000],lexical,64,2009,used)
    test={"new_wording":t1,"new_range":t2,"lexical_transfer":t3}
    sets=[{n for row in rows for n in row["key"]} for rows in (train,dev,t1,t2,t3)]
    if any(a&b for i,a in enumerate(sets) for b in sets[i+1:]) or any(a&oldvalues for a in sets):raise ValueError("value leakage")
    def distractors(rows,heldout=False):
        return [("Q: Record {a} and {b}. What are the two readings?\nJANUS:" if heldout else "Q: Values {a} and {b}. Repeat both numbers.\nJANUS:").format(a=r["key"][0],b=r["key"][1]) for r in rows[::4]]
    root=pathlib.Path("janus_model");checkpoint=root/"checkpoints/promoted.pt"
    anchor=root/"eval/JANUS_ANCHOR_EVAL-v1.txt";receipt=root/"receipts/training-47861785077.json"
    if sha(checkpoint)!=WEIGHTS or sha(anchor)!=ANCHOR or git("hash-object",str(receipt))!=RECEIPT:raise ValueError("base mismatch")
    parent,_=load_checkpoint(checkpoint,expected_sha256=WEIGHTS);parent.eval()
    for p in parent.parameters():p.requires_grad_(False)
    parent_digest=tensor_digest(parent);protected=tokens(anchor);replay=tokens(receipt)
    historic=eval_loss(parent,protected,24,8,1366);proxy,_=genesis_anchor(parent,None,protected)
    base={k:exam(parent,v) for k,v in test.items()}
    arms=("bottleneck_control","causal_transfer");steps=240
    write(out/"contract.json",{"version":"R1.4H","previous_run":47892977632,"previous_artifact":16091303862,
        "archive_sha256":expected_archive,"checkpoint_sha256":expected,"weights":WEIGHTS,"train":train,"dev":dev,"test":test,
        "excluded_historical_values":len(oldvalues),"arms":arms,"steps":steps,
        "forecast":"dev80 oracle-minus-natural gap indicates residual representational bottleneck; compare final intervention advantage at equal steps",
        "gate":{"min_correct":192,"min_pairs":96,"min_gain":16,"min_quartets":32,"min_route_on":244,
                "max_anchor_fp":9,"max_distractor_fp":9,"active_proxy_relative_max":0.0005,
                "oracle_binding_exact":True,"min_flip_fraction_of_correct":0.9},
        "scope":"numeric relations only; some lexical tokens historically seen; learned specialist bottleneck imposed in both arms; interventions not native score; independent custody absent"})
    summary=[]
    for seed in expected:
        original=IntentSpecialist(parent.config.d_model);original.load_state_dict(inherited[seed],strict=True)
        legacy={}
        for k,v in test.items():
            original.routing=True
            routed=pair_stats(genesis_exam(parent,original,v))
            result=causal_interventions(parent,original,v,legacy=True)
            rows=result.pop("rows");legacy[k]={"routed":routed,**result}
            write(out/(f"{seed}-legacy-{k}.json"),rows)
        write(out/(f"{seed}-legacy.json"),legacy)
        for arm in arms:
            torch.manual_seed(seed)
            model=CausalSpecialist(parent.config.d_model)
            missing,unexpected=model.load_state_dict(inherited[seed],strict=False)
            if unexpected or not missing or any(not n.startswith(("causal_bridge.","route_delta.")) for n in missing):raise ValueError("inheritance mismatch")
            if any(not torch.equal(model.state_dict()[k],v) for k,v in inherited[seed].items()):raise ValueError("inherited tensor mismatch")
            activeprefix=("intent_encoder.","intent_attention.","intent_delta.","relation_delta.","decoder.","readout.","router.","route_delta.","causal_bridge.")
            for n,p in model.named_parameters():p.requires_grad_(n.startswith(activeprefix))
            frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
            active=[p for p in model.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(active,lr=0.0007,weight_decay=0)
            rng=random.Random(seed);g=torch.Generator().manual_seed(seed)
            groups=[train[i:i+4] for i in range(0,len(train),4)]
            trace=[];initial=tensor_digest(model)
            for step in range(steps):
                model.train();model.routing=False;model.intervention=None
                rows=flatten(rng.sample(groups,4));opt.zero_grad()
                logits,targets,roles,digits,rel,intent=genesis_batch(parent,model,rows)
                binding=model.last_binding;route=model.last_route;y=causal_labels(rows)
                _,r,q=diagnostic_labels(rows)
                ce=F.cross_entropy(logits.reshape(-1,258),targets.reshape(-1))
                head=F.cross_entropy(intent,q)+F.cross_entropy(rel,r)+F.cross_entropy(binding,y)
                # Independent paraphrase of each prompt with same ordered operands
                # and semantic direction; train invariance of learned probabilities.
                paraphrase=[]
                for i,row in enumerate(rows):
                    a,b=row["key"]
                    if not row["relation"]:a,b=b,a
                    tpl,words=templates[(step+i+1)%len(templates)]
                    paraphrase.append({**row,"prompt":tpl.format(a=a,b=b,word=words[row["direction"]])})
                px,pl=prompt_batch(paraphrase)
                _,_,_,pr,pq=model.encode(parent.token(px),pl)
                invariant=F.mse_loss(pr.softmax(-1),rel.softmax(-1))+F.mse_loss(pq.softmax(-1),intent.softmax(-1))
                # Intervention training changes labels only in a separate branch;
                # no oracle inputs to the natural path. Counterfactual targets
                # are byte sequences, not a hardcoded inference mapping.
                model.intervention=F.one_hot(y,2).float()
                ol,ot,*_=genesis_batch(parent,model,rows)
                oracle_loss=F.cross_entropy(ol.reshape(-1,258),ot.reshape(-1))
                flipped=[{**row,"answer":" no" if row["answer"]==" yes" else " yes"} for row in rows]
                model.intervention=F.one_hot(1-y,2).float()
                fl,ft,*_=genesis_batch(parent,model,flipped)
                flip_loss=F.cross_entropy(fl.reshape(-1,258),ft.reshape(-1))
                model.intervention=None
                rx,ry=batch_from(replay,8,128,g)
                length=24+step%73;rx=rx[:,:length]
                with torch.no_grad():emb=parent.token(rx);raw,_=parent(rx)
                nctx,*_=model.encode(emb,torch.full((len(rx),),length,dtype=torch.long))
                neg=model.last_route
                near=causal_negative(parent,model,distractors(rows))
                route_loss=F.binary_cross_entropy_with_logits(route,torch.ones_like(route))+F.binary_cross_entropy_with_logits(neg,torch.zeros_like(neg))+F.binary_cross_entropy_with_logits(near,torch.zeros_like(near))
                dx=torch.full((len(rx),1),ByteTokenizer.BOS,dtype=torch.long)
                residual=model.decode(parent.token(dx),nctx)[:,0]*neg.sigmoid()[:,None]
                kl=F.kl_div(F.log_softmax(raw[:,-1]+residual,-1),F.softmax(raw[:,-1],-1),reduction="batchmean")
                total=ce+head+route_loss+kl+0.5*invariant+(0.5*(oracle_loss+flip_loss) if arm=="causal_transfer" else 0.)
                if not torch.isfinite(total):raise ValueError("nonfinite objective")
                total.backward();torch.nn.utils.clip_grad_norm_(active,1.);opt.step()
                entry={"step":step+1,"ce":float(ce.detach()),"head":float(head.detach()),"invariance":float(invariant.detach()),
                       "oracle_ce":float(oracle_loss.detach()),"flip_ce":float(flip_loss.detach()),"replay_kl":float(kl.detach())}
                if step+1 in (80,160,240):
                    model.routing=True
                    entry["dev"]=pair_stats(genesis_exam(parent,model,dev))
                    entry["heads"]=binding_metrics(parent,model,dev)
                    d=causal_interventions(parent,model,dev);d.pop("rows");entry["interventions"]=d
                    torch.save({"state":model.state_dict(),"base":WEIGHTS,"inherited_sha":expected[seed],"step":step+1},out/(f"{seed}-{arm}-stage{step+1}.pt"))
                trace.append(entry)
            if any(not torch.equal(p,frozen[n]) for n,p in model.named_parameters() if n in frozen):raise ValueError("frozen representation changed")
            if tensor_digest(model)==initial:raise ValueError("no trained change")
            model.routing=True
            results={k:genesis_exam(parent,model,v) for k,v in test.items()}
            heads={k:binding_metrics(parent,model,v) for k,v in test.items()}
            interventions={}
            for k,v in test.items():
                result=causal_interventions(parent,model,v)
                rows=result.pop("rows");interventions[k]=result
                write(out/(f"{seed}-{arm}-{k}-interventions.json"),rows)
            model.routing=True
            before,after=genesis_anchor(parent,model,protected)
            if before!=proxy or tensor_digest(parent)!=parent_digest or eval_loss(parent,protected,24,8,1366)!=historic or {k:exam(parent,v) for k,v in test.items()}!=base:raise ValueError("protected parent changed")
            g2=torch.Generator().manual_seed(1999);fp=0;nneg=0
            with torch.no_grad():
                for bi in range(24):
                    x,_targets=batch_from(protected,8,128,g2)
                    length=24+(bi*3)%73;x=x[:,:length]
                    model.encode(parent.token(x),torch.full((len(x),),length,dtype=torch.long))
                    fp+=int((model.last_route>=0).sum());nneg+=len(x)
                near_fp={}
                for k,v in test.items():
                    prompts=distractors(v,heldout=True);near_fp[k]=int((causal_negative(parent,model,prompts)>=0).sum())
            name=f"{seed}-{arm}";dest=out/(name+".pt")
            torch.save({"state":model.state_dict(),"base":WEIGHTS,"inherited_sha":expected[seed],"routing":True,"promotion":False},dest)
            row={"seed":seed,"arm":arm,"cells":{k:pair_stats(v) for k,v in results.items()},"heads":heads,
                 "interventions":interventions,"quartets_correct":{k:sum(all(r["correct"] for r in v[i:i+4]) for i in range(0,len(v),4)) for k,v in results.items()},
                 "active_proxy_relative_change":after/proxy-1,"route_false_positives":fp,"route_negative_total":nneg,
                 "near_false_positives":near_fp,"near_negative_per_cell":64,
                 "parent_exact":True,"frozen_binding_exact":True,"trainable_parameters":sum(p.numel() for p in active),
                 "checkpoint_sha256":sha(dest),"inherited_sha":expected[seed],"dev80":trace[79],"dev160":trace[159],"dev240":trace[239]}
            write(out/(name+".json"),{"summary":row,"rows":results,"trace":trace});summary.append(row)
    comparisons=[]
    for seed in expected:
        c,a=[r for r in summary if r["seed"]==seed]
        gains={k:a["cells"][k]["correct"]-c["cells"][k]["correct"] for k in test}
        causal=all(a["interventions"][k]["correct_natural"]>0 and a["interventions"][k]["correct_natural_then_opposite"]>=0.9*a["interventions"][k]["correct_natural"] for k in test)
        passed=all(a["cells"][k]["correct"]>=192 and a["cells"][k]["both_correct"]>=96 and gains[k]>=16 and a["quartets_correct"][k]>=32 and a["heads"][k]["route_on"]>=244 and a["heads"][k]["oracle_binding_correct"]==256 and a["near_false_positives"][k]<=9 for k in test)
        passed=passed and causal and a["active_proxy_relative_change"]<=0.0005 and a["route_false_positives"]<=9
        comparisons.append({"seed":seed,"gains":gains,"causal_flip_gate":causal,"pass":passed})
    if sha(checkpoint)!=WEIGHTS or tensor_digest(parent)!=parent_digest:raise ValueError("parent changed")
    write(out/"result.json",{"version":"R1.4H","status":"SHADOW_PASS" if all(c["pass"] for c in comparisons) else "SHADOW_FAIL",
        "baseline_cells":{k:pair_stats(v) for k,v in base.items()},"historical_anchor":historic,"next_byte_proxy":proxy,
        "runs":summary,"comparisons":comparisons,"parent_exact":True,"independent_custody":False,
        "native_admission":False,"new_score":None,"ego_tears":"LOCKED","paid_model_calls":0})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=pathlib.Path,required=True)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--historical-r14",action="store_true")
    group.add_argument("--historical-r14b",action="store_true")
    group.add_argument("--historical-r14c",action="store_true")
    group.add_argument("--historical-r14d",action="store_true")
    group.add_argument("--binding-archive",type=pathlib.Path)
    group.add_argument("--intent-archive",type=pathlib.Path)
    group.add_argument("--causal-archive",type=pathlib.Path)
    args=p.parse_args()
    if args.causal_archive is not None: causal_run(args.out,args.causal_archive)
    elif args.intent_archive is not None: intent_run(args.out,args.intent_archive)
    elif args.binding_archive is not None: binding_run(args.out,args.binding_archive)
    else: (main if args.historical_r14 else repair if args.historical_r14b else crystal if args.historical_r14c else diagnostic if args.historical_r14d else genesis)(args.out)
