"""AUTODIDACT R1.3C: bounded native skill acquisition with parent replay.
Public synthetic diagnostic, not blind proof or production admission.
Train only disposable candidates; never change the parent checkpoint.
"""
import hashlib
import json
import math
import random
from pathlib import Path
import os
import torch
import torch.nn.functional as F
from janus_model.model import ByteTokenizer
from janus_model.checkpoint_admission import PROMOTED, PROMOTED_STATE, preflight, sha256_file
from janus_model.train_registry import load_checkpoint, save_checkpoint
from janus_model.competency_baseline import TASKS, SEED, MAX_NEW_TOKENS, score_response
from tools import essence_v16_real_checkpoint_bench as frozen

STEPS=240
BATCH=8
LR=0.0003
REPLAY_WEIGHT=4.0
SEED_TRAIN=1303001
REPLAY_BLOB="63499f6025863e69622150836cc1d37f681bb68a"
TRAIN_ADD=("Add {a} and {b}.", "Calculate {a}+{b}.", "What is the sum of {a} and {b}?")
TEST_ADD=("Find the total of {a} plus {b}.", "Give the result of adding {a} to {b}.")
TRAIN_LET=("Which letter follows {a}?", "Next uppercase letter after {a}.", "In the alphabet, what comes after {a}?")
TEST_LET=("Give the alphabet successor of {a}.", "Write the letter immediately following {a}.")
HELD_LETTERS=set("CJQW")
def canon(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
def digest(x):
    return hashlib.sha256(canon(x)).hexdigest()
def seal(x):
    return {**x,"receipt_sha256":digest(x)}
def held_pair(a,b):
    a,b=sorted((a,b))
    return (a*7+b*3)%5==0
def row(skill,prompt,answer,relation):
    return {"skill":skill,"prompt":"Q: "+prompt+"\nJANUS:","answer":str(answer),"relation":relation}
def datasets():
    train=[]; test=[]; paraphrase=[]
    for a in range(5):
        for b in range(5):
            relation="ADD:"+str(min(a,b))+":"+str(max(a,b))
            if held_pair(a,b):
                for t in TEST_ADD:test.append(row("ADD",t.format(a=a,b=b),a+b,relation))
            else:
                for t in TRAIN_ADD:train.append(row("ADD",t.format(a=a,b=b),a+b,relation))
                for t in TEST_ADD:paraphrase.append(row("ADD",t.format(a=a,b=b),a+b,relation))
    for a in "ABCDEFGHIJKLMNOPQRSTUVWXY":
        relation="NEXT:"+a
        if a in HELD_LETTERS:
            for t in TEST_LET:test.append(row("NEXT",t.format(a=a),chr(ord(a)+1),relation))
        else:
            for t in TRAIN_LET:train.append(row("NEXT",t.format(a=a),chr(ord(a)+1),relation))
            for t in TEST_LET:paraphrase.append(row("NEXT",t.format(a=a),chr(ord(a)+1),relation))
    prompts=lambda rs:{r["prompt"] for r in rs}
    assert len(prompts(train))==len(train) and len(prompts(test))==len(test)
    assert not prompts(train)&prompts(test) and not prompts(train)&prompts(paraphrase)
    assert not {r["relation"] for r in train}&{r["relation"] for r in test}
    assert not prompts(train)&{"Q: "+q+"\nJANUS:" for _,q,_ in TASKS}
    return train,test,paraphrase

def batch(rows):
    xs=[];ys=[]
    for r in rows:
        prefix=ByteTokenizer.encode(r["prompt"],bos=True)
        seq=prefix+ByteTokenizer.encode(r["answer"],eos=True)
        x=seq[:-1]; y=seq[1:]
        y[:len(prefix)-1]=[-100]*(len(prefix)-1)
        xs.append(x);ys.append(y)
    n=max(map(len,xs))
    return torch.tensor([x+[0]*(n-len(x)) for x in xs]),torch.tensor([y+[-100]*(n-len(y)) for y in ys])
@torch.inference_mode()
def free_answer(model,prompt):
    ids=ByteTokenizer.encode(prompt,bos=True)
    if len(ids)+4>model.config.context_length:raise ValueError("CONTEXT_BOUND")
    out=[]
    for _ in range(4):
        logits,_=model(torch.tensor([ids+out]))
        nxt=int(logits[0,-1].argmax())
        out.append(nxt)
        if nxt==ByteTokenizer.EOS:break
    # No answer restriction, parser repair, choice masking or external solver.
    return ByteTokenizer.decode(out),out
@torch.inference_mode()
def exam(model,rows):
    model.eval()
    detail=[]
    for r in rows:
        answer,ids=free_answer(model,r["prompt"])
        detail.append({"skill":r["skill"],"prompt":r["prompt"],"relation":r["relation"],
          "expected":r["answer"],"generated":answer,"tokens":ids,
          "correct":ids==ByteTokenizer.encode(r["answer"],eos=True),
          "first_token_correct":ids[0]==ord(r["answer"])})
    summary={}
    for s in ("ADD","NEXT"):
        rs=[r for r in detail if r["skill"]==s]
        summary[s]={"n":len(rs),"exact":sum(r["correct"] for r in rs),"first_token":sum(r["first_token_correct"] for r in rs)}
    return {"summary":summary,"rows":detail}
@torch.inference_mode()
def protected(model,cohorts):
    model.eval()
    loss,_=frozen.evaluate(model,cohorts)
    tasks=[]
    for i,(task,q,answer) in enumerate(TASKS):
        prompt="Q: "+q+"\nJANUS:"
        torch.manual_seed(SEED+i)
        ids=ByteTokenizer.encode(prompt,bos=True)
        generated=ByteTokenizer.decode(model.generate(torch.tensor([ids]),max_new_tokens=MAX_NEW_TOKENS,temperature=.65,top_k=20)[0].tolist())
        tasks.append({"task":task,**score_response(q,answer,generated)})
    return {"loss":{k:v["mean_cross_entropy"] for k,v in loss.items()},"tasks":tasks}

def forecast():
    # Fixed before training; explicitly a hypothesis, not a trained TACHYON probability.
    return {"method":"prior_hypothesis_not_calibrated_TACHYON","protected_better_retention":True,
            "heldout_exact_gain_each_skill":True,"nonregression_tolerance":0.0005}

def assess(base,candidate):
    old=base["protected"]; new=candidate["protected"]
    loss_ok=all(new["loss"][k]<=v*1.0005 for k,v in old["loss"].items())
    task_ok=all(not a["exact_match"] or b["exact_match"] for a,b in zip(old["tasks"],new["tasks"]))
    no_lost=all(not a["correct"] or b["correct"] for split in ("heldout","paraphrase") for a,b in zip(base[split]["rows"],candidate[split]["rows"]))
    # At least 80% exact on BOTH held-out and paraphrase groups per skill,
    # meaningful gain on previously unsolved held-out examples, and zero lost answers.
    transfer=all(candidate[split]["summary"][s]["exact"]*5>=candidate[split]["summary"][s]["n"]*4 for split in ("heldout","paraphrase") for s in ("ADD","NEXT"))
    gain=all(candidate["heldout"]["summary"][s]["exact"]>base["heldout"]["summary"][s]["exact"] for s in ("ADD","NEXT"))
    return {"protected_loss":loss_ok,"protected_tasks":task_ok,"no_lost_answers":no_lost,
            "public_transfer_threshold":transfer,"heldout_gain_both_skills":gain,
            "status":"PUBLIC_SKILL_GAIN_CANDIDATE_ONLY" if all((loss_ok,task_ok,no_lost,transfer,gain)) else "HOLD"}

def train(parent, candidate, rows, replay, weight):
    rng=random.Random(SEED_TRAIN)
    torch.manual_seed(SEED_TRAIN)
    opt=torch.optim.AdamW(candidate.parameters(),lr=LR,weight_decay=0.01)
    parent.eval();candidate.train()
    history=[]
    for step in range(STEPS):
        x,y=batch(rng.sample(rows,BATCH))
        starts=[rng.randrange(len(replay)-49) for _ in range(4)]
        r=torch.tensor([replay[s:s+48] for s in starts])
        logits,_=candidate(x)
        ce=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
        if weight:
            with torch.no_grad(): teacher,_=parent(r)
            student,_=candidate(r)
            kl=F.kl_div(F.log_softmax(student,-1),F.softmax(teacher,-1),reduction="batchmean")/r.shape[1]
        else:kl=torch.zeros(())
        loss=ce+weight*kl
        if not bool(torch.isfinite(loss)):raise ValueError("NONFINITE_TRAINING")
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
        if step in (0,STEPS-1) or (step+1)%40==0:
            history.append({"step":step+1,"answer_ce":float(ce.detach()),"replay_kl":float(kl.detach()),"total":float(loss.detach())})
    return history

def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out=Path("runtime/protected-skill-acquisition");out.mkdir(parents=True,exist_ok=False)
    parent_hash=preflight(PROMOTED); state_hash=sha256_file(PROMOTED_STATE)
    parent,_=load_checkpoint(PROMOTED,expected_sha256=parent_hash)
    parent.eval()
    if frozen.blob_sha(frozen.FROZEN)!=frozen.FROZEN_BLOB or frozen.blob_sha(frozen.ANCHOR)!=frozen.ANCHOR_BLOB or frozen.blob_sha(Path("README.md"))!=REPLAY_BLOB:
        raise ValueError("FROZEN_DATA_PIN")
    replay=ByteTokenizer.encode(Path("README.md").read_text(),bos=True,eos=True)
    train_rows,heldout,para=datasets()
    data={"train":train_rows,"heldout":heldout,"paraphrase":para,"replay_git_blob":REPLAY_BLOB,"public_not_blind":True}
    (out/"DATASET.json").write_bytes(canon(data)+b"\n")
    config={"steps":STEPS,"batch":BATCH,"lr":LR,"replay_weight":REPLAY_WEIGHT,"seed":SEED_TRAIN}
    prior=seal({"parent":parent_hash,"dataset_sha256":digest(data),"config":config,"forecast":forecast()})
    (out/"PRETRAIN_FORECAST.json").write_bytes(canon(prior)+b"\n")
    cohorts=frozen.build_inputs(frozen.json_read(frozen.FROZEN))
    def report(model):
        return {"heldout":exam(model,heldout),"paraphrase":exam(model,para),"protected":protected(model,cohorts)}
    # No candidate selection using test results; both arms are fixed before training.
    base=report(parent)
    results={}
    for name,w in (("unprotected",0.0),("protected",REPLAY_WEIGHT)):
        child,_=load_checkpoint(PROMOTED,expected_sha256=parent_hash)
        history=train(parent,child,train_rows,replay,w)
        if not any(not torch.equal(a,b) for a,b in zip(parent.parameters(),child.parameters())):
            raise ValueError("NO_PARAMETER_CHANGE")
        path=out/(name+".pt")
        save_checkpoint(path,child,{"parent_sha256":parent_hash,"scope":"RESEARCH_ONLY","arm":name,"steps":STEPS})
        h=sha256_file(path)
        restored,_=load_checkpoint(path,expected_sha256=h)
        if not all(torch.equal(v,restored.state_dict()[k]) for k,v in child.state_dict().items()):
            raise ValueError("CANDIDATE_ROUNDTRIP")
        result=report(restored)
        results[name]={"model_sha256":h,"bytes":path.stat().st_size,"exact_tensor_roundtrip":True,
                       "training":history,"report":result,"gate":assess(base,result)}
    if sha256_file(PROMOTED)!=parent_hash or sha256_file(PROMOTED_STATE)!=state_hash or report(parent)!=base:
        raise ValueError("PARENT_MUTATED")
    receipt=seal({"schema":"janus.organism.protected_skill_acquisition.r13c.v1",
        "source_commit":os.environ.get("GITHUB_SHA"),"run_id":os.environ.get("GITHUB_RUN_ID"),
        "parent_sha256":parent_hash,"dataset_sha256":digest(data),"forecast_sha256":prior["receipt_sha256"],
        "counts":{"train":len(train_rows),"heldout":len(heldout),"paraphrase":len(para)},
        "parent":base,"arms":results,"training_performed":True,"parent_unchanged":True,
        "public_not_blind":True,"independent_snap":False,"production_authority":False,
        "gs_delta":None,"provider_calls":0,"paid_budget":0})
    (out/"RECEIPT.json").write_bytes(canon(receipt)+b"\n")
    print("SKILL_ACQUISITION",json.dumps({"counts":receipt["counts"],"parent":{k:base[k]["summary"] for k in ("heldout","paraphrase")},"parent_loss":base["protected"]["loss"],
      "arms":{name:{"heldout":v["report"]["heldout"]["summary"],"paraphrase":v["report"]["paraphrase"]["summary"],"loss":v["report"]["protected"]["loss"],"gate":v["gate"],"training":v["training"],"sha256":v["model_sha256"]} for name,v in results.items()},"receipt_sha256":receipt["receipt_sha256"]},sort_keys=True))

if __name__=="__main__":main()
