"""R1.1 adaptive shadow. Real native training, no production write authority."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from janus_model.model import JanusModelConfig, JanusTinyTransformer, ByteTokenizer
from janus_model.train_registry import batch_from, tokens, load_checkpoint, save_checkpoint
from janus_model.checkpoint_admission import PROMOTED, checked_config, sha256_file
from janus_model.context_evolution_r1 import score
from janus_model.competency_baseline import TASKS, SEED, MAX_NEW_TOKENS, score_response

def plan(old, pressure, prior_hold, heads=4, layers=2):
    if type(old) is not int or old < 32 or not math.isfinite(pressure) or not 0 <= pressure <= 1:
        raise ValueError("INVALID_CONTEXT_EVIDENCE")
    if pressure < .2:
        return {"status":"HOLD_LOW_DEMAND"}
    # A failed doubling reduces the next mutation size.
    new = old + max(16, old//2 if prior_hold else old)
    if new > 1024:
        return {"status":"HOLD_CPU_PROFILE_REVIEW"}
    # Conservative attention score workspace estimate, not total process memory.
    batch = min(4, (32*1024**2)//(4*heads*layers*new*new))
    if batch < 1:
        return {"status":"HOLD_ATTENTION_BUDGET"}
    return {"status":"PROBE", "target":new, "batch":batch,
            "attention_score_bytes_estimate":4*heads*layers*new*new*batch,
            "attention_backend":"EXISTING_DENSE_ADAPTIVE_BATCH"}

def expand(base, target):
    old=base.config.context_length
    if target <= old:
        raise ValueError("CONTEXT_MUST_GROW")
    cfg=JanusModelConfig.from_dict(checked_config({**base.config.to_dict(),"context_length":target}))
    candidate=JanusTinyTransformer(cfg)
    state=candidate.state_dict()
    with torch.no_grad():
        for k,v in base.state_dict().items():
            if k=="pos.weight":
                state[k][:old].copy_(v)
                # Adjacent extrapolation, avoiding periodic aliasing of absolute positions.
                slope=(v[-1]-v[-8])/7
                for i in range(old,target):
                    state[k][i].copy_(v[-1]+slope*min(i-old+1,8))
            else:
                state[k].copy_(v)
    candidate.load_state_dict(state,strict=True)
    return candidate

def pair(old,new,rng):
    # Identical suffixes, contrasting early facts, randomized filler.
    # The fact is deliberately outside the incumbent's receptive window.
    prefix="K="
    suffix="\nK="
    filler="".join(rng.choice("abcdefghijklmnopqrstuvwxyz .,:") for _ in range(new-len(prefix)-2-len(suffix)))
    a=prefix+"0;"+filler+suffix
    b=prefix+"1;"+filler+suffix
    assert len(a)==new and a[-old:]==b[-old:]
    return torch.tensor([ByteTokenizer.encode(a),ByteTokenizer.encode(b)]),torch.tensor([48,49])

@torch.no_grad()
def retrieval(model,old,new,seed,count=64,window=None):
    model.eval()
    rng=random.Random(seed)
    wins=greedy=0
    for _ in range(count):
        x,y=pair(old,new,rng)
        logits,_=model(x[:,-(window or model.config.context_length):])
        last=logits[:,-1]
        pred=last[:,[48,49]].argmax(-1)+48
        wins+=int(bool((pred==y).all()))
        greedy+=int(bool((last.argmax(-1)==y).all()))
    return {"paired_forced_choice_correct":wins,"paired_full_vocab_correct":greedy,"pairs":count}

@torch.no_grad()
def competencies(model, window=None):
    model.eval()
    result=[]
    # Fixed public smoke suite, not independent certification.
    for i,(task,question,expected) in enumerate(TASKS):
        prompt=f"Q: {question}\nJANUS:"
        idx=torch.tensor([ByteTokenizer.encode(prompt,bos=True)])
        torch.manual_seed(SEED+i)
        # Use identical effective rolling window for both models.
        for _ in range(MAX_NEW_TOKENS):
            logits,_=model(idx[:,-(window or model.config.context_length):])
            logits=logits[:,-1]/.65
            top,_=torch.topk(logits,20)
            logits=logits.masked_fill(logits<top[:,-1:],float("-inf"))
            nxt=torch.multinomial(logits.softmax(-1),1)
            idx=torch.cat((idx,nxt),dim=1)
            if int(nxt.item())==ByteTokenizer.EOS:
                break
        result.append({"task":task,"exact":score_response(question,expected,ByteTokenizer.decode(idx[0].tolist()))["exact_match"]})
    return result

def gate(metrics, exam, base_comp, candidate_comp, finite):
    return (finite and all(math.isfinite(v) for v in metrics.values())
            and metrics["short_replay_delta_nll"]<=.02
            and metrics["candidate_full_nll"]<metrics["incumbent_tail_nll"]
            and metrics["candidate_full_nll"]<metrics["candidate_tail_nll"]-.01
            and exam["pairs"]>=64 and exam["paired_full_vocab_correct"]>=math.ceil(.8*exam["pairs"])
            and len(base_comp)==len(candidate_comp)==len(TASKS)
            and all(a["task"]==b["task"] and (not a["exact"] or b["exact"]) for a,b in zip(base_comp,candidate_comp)))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--train",type=Path,required=True)
    ap.add_argument("--holdout",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--steps",type=int,default=240)
    ap.add_argument("--pressure-observations",type=Path)
    args=ap.parse_args()
    if not 1<=args.steps<=480 or args.out.exists() or sha256_file(args.train)==sha256_file(args.holdout):
        raise ValueError("INVALID_EXPERIMENT")
    torch.set_num_threads(2)
    torch.manual_seed(12478)
    parent=sha256_file(PROMOTED)
    base,_=load_checkpoint(PROMOTED,expected_sha256=parent)
    base.eval()
    old=base.config.context_length
    train,heldout=tokens(args.train),tokens(args.holdout)
    sizes=[len(line.encode("utf-8")) for line in args.train.read_text(encoding="utf-8").splitlines() if line.strip()]
    pressure=sum(n>old for n in sizes)/max(1,len(sizes))
    # Prior R1 HOLD is bound to the exact incumbent tested in run 47707975242.
    prior_hold=parent=="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
    line_pressure=pressure
    observed=None
    if args.pressure_observations:
        from janus_model.context_metabolism_r12 import pressure as measured_pressure
        observed=measured_pressure(json.loads(args.pressure_observations.read_text()),parent,old)
        pressure=observed["pressure"]
    policy=plan(old,pressure,prior_hold,base.config.n_heads,base.config.n_layers)
    args.out.mkdir(parents=True)
    receipt={"schema":"janus.context_homeostasis.r1.1","parent_sha256":parent,"old_context":old,
             "policy":policy,"corpus_line_pressure_proxy":line_pressure,"observed_pressure":observed,"prior_hold_applied":prior_hold,
             "promoted":False,"external_model_calls":0,"paid_provider_calls":0,
             "train_sha256":sha256_file(args.train),"holdout_sha256":sha256_file(args.holdout)}
    if policy["status"]!="PROBE":
        receipt["status"]=policy["status"]
    else:
        start=time.monotonic()
        new=policy["target"]
        candidate=expand(base,new)
        before=score(base,candidate,heldout)
        incumbent_comp=competencies(base,old)
        rng=random.Random(41021)
        g=torch.Generator().manual_seed(4137)
        opt=torch.optim.AdamW(candidate.parameters(),lr=1e-4,weight_decay=0)
        for step in range(args.steps):
            candidate.train()
            # Gradual context curriculum; protected short-context distillation.
            length=old+max(1,math.ceil((new-old)*min(1,(step+1)/(args.steps*.6))))
            x,y=batch_from(train,policy["batch"],length,g)
            opt.zero_grad(set_to_none=True)
            _,loss=candidate(x,y)
            sx,sy=batch_from(train,2,old,g)
            candidate.eval()
            with torch.no_grad():
                teacher,_=base(sx)
            student,short_loss=candidate(sx,sy)
            kl=F.kl_div(student.log_softmax(-1),teacher.softmax(-1),reduction="none").sum(-1).mean()
            loss=loss+.5*short_loss+2*kl
            # Separate randomized training pairs; evaluation seeds never used here.
            if step%4==0:
                px,py=pair(old,new,rng)
                pred,_=candidate(px)
                loss=loss+.2*F.cross_entropy(pred[:,-1],py)
            if not torch.isfinite(loss):
                raise RuntimeError("NONFINITE_LOSS")
            loss.backward()
            candidate.pos.weight.grad[:old].zero_()
            torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        after=score(base,candidate,heldout)
        exam=retrieval(candidate,old,new,seed=802019)
        control=retrieval(base,old,new,seed=802019)
        short_control=retrieval(candidate,old,new,seed=802019,window=old)
        comp=competencies(candidate,old)
        finite=all(bool(torch.isfinite(t).all()) for t in candidate.state_dict().values())
        passed=gate(after,exam,incumbent_comp,comp,finite) and control["paired_full_vocab_correct"]==0 and short_control["paired_full_vocab_correct"]==0
        receipt.update({"status":"ELIGIBLE_FOR_SEPARATE_ADMISSION_REVIEW" if passed else "HOLD",
                        "candidate_context":new,"before":before,"after":after,
                        "retrieval":exam,"incumbent_truncated_control":control,"candidate_truncated_control":short_control,
                        "competency_base":incumbent_comp,"competency_candidate":comp,
                        "finite":finite,"steps":args.steps,"elapsed_seconds":time.monotonic()-start,
                        "old_position_weights_exact":bool(torch.equal(base.pos.weight,candidate.pos.weight[:old])),
                        "synthetic_exam_not_blind":True,"general_long_context_proven":False})
        if finite:
            path=args.out/"candidate.pt"
            save_checkpoint(path,candidate,{"parent_sha256":parent,"context_evolution":"R1.1_SHADOW"})
            receipt["candidate_sha256"]=sha256_file(path)
    if sha256_file(PROMOTED)!=parent:
        raise RuntimeError("PARENT_CHANGED")
    (args.out/"receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps(receipt,sort_keys=True))

if __name__=="__main__":
    main()
