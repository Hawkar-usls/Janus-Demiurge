"""R4: train a small isolated neural address head over frozen native activations.
Synthetic route tasks; no production mutation. All decisions and errors retained.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path
import torch
from torch import nn
from janus_model.model import ByteTokenizer
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint
from janus_model.cognitive_innervation_r2 import seal

TAGS=("red","blue","gold","green")
def fixture(seed,distractors=16):
    rng=random.Random(seed)
    target=rng.choice(TAGS)
    graph={}
    labels={}
    root="root"
    # Two independent decisions; wrong first choice leads to dead end.
    cur=root
    for depth in range(2):
        good=f"n{rng.randrange(10**8):08d}"
        bad=f"b{rng.randrange(10**8):08d}"
        labels[good]=target
        labels[bad]=rng.choice([t for t in TAGS if t!=target])
        options=[good,bad];rng.shuffle(options)
        graph[cur]=options
        graph[bad]=[]
        cur=good
    graph[cur]=[]
    answer=rng.randrange(2)
    for i in range(distractors):
        graph[f"d{i}"]=[]
        labels[f"d{i}"]=rng.choice(TAGS)
    return {"root":root,"graph":graph,"labels":labels,"target":target,"terminal":cur,"answer":answer}

def prompt(target,options,labels):
    # Exact candidate IDs are held by the deterministic address dispatcher.
    # The neural model chooses A or B using only local labels.
    return f"Find {target}. A:{labels[options[0]]} B:{labels[options[1]]}. Choose A or B:"

@torch.no_grad()
def features(model,text):
    ids=ByteTokenizer.encode(text,bos=True)
    if len(ids)>model.config.context_length:raise ValueError("WINDOW_HOLD")
    seen=[]
    handle=model.norm.register_forward_hook(lambda _m,_i,x:seen.append(x[0,-1].detach().clone()))
    try:
        logits,_=model(torch.tensor([ids]))
    finally:
        handle.remove()
    if len(seen)!=1 or not torch.isfinite(seen[0]).all():raise RuntimeError("RECEPTOR_HOLD")
    return seen[0],logits[0,-1].detach(),len(ids)

def examples(model,start,count):
    x=[];y=[];cost=0
    for i in range(count):
        f=fixture(start+i)
        for current,options in f["graph"].items():
            if len(options)!=2:continue
            v,_,tokens=features(model,prompt(f["target"],options,f["labels"]))
            x.append(v);y.append(int(f["labels"][options[1]]==f["target"]));cost+=tokens*tokens
    return torch.stack(x),torch.tensor(y),cost

def train(model,start=51000,count=128):
    x,y,cost=examples(model,start,count)
    torch.manual_seed(7001)
    head=nn.Sequential(nn.Linear(model.config.d_model,32),nn.Tanh(),nn.Linear(32,2))
    opt=torch.optim.AdamW(head.parameters(),lr=.003)
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.cross_entropy(head(x),y)
        loss.backward();opt.step()
    return head.eval(),{"training_examples":len(y),"training_accuracy":float((head(x).argmax(-1)==y).float().mean()),"training_native_forward_calls":len(y),"training_attention_pairs_upper_bound":cost}

@torch.no_grad()
def evaluate(model,head,start,count,distractors):
    modes=("TRAINED_HEAD","BASE_NATIVE","RANDOM","EXACT_MATCH")
    scores={m:{"tasks":count,"terminal_correct":0,"route_steps":0,"native_forward_calls":0,"attention_pairs_upper_bound":0,"native_answer_full_vocab_correct":0,"native_answer_forced_correct":0} for m in modes}
    rows=[];parent=None
    for i in range(count):
        f=fixture(start+i,distractors)
        for mode in modes:
            c=scores[mode];cur=f["root"];steps=[]
            rng=random.Random(start+i+991)
            for hop in range(2):
                options=f["graph"][cur]
                if len(options)!=2:break
                if mode in ("TRAINED_HEAD","BASE_NATIVE"):
                    v,logits,tokens=features(model,prompt(f["target"],options,f["labels"]))
                    c["native_forward_calls"]+=1;c["attention_pairs_upper_bound"]+=tokens*tokens
                    out=head(v) if mode=="TRAINED_HEAD" else logits[[65,66]]
                    choice=int(out.argmax())
                    sensory={"rms":float(v.square().mean().sqrt()),"peak":float(v.abs().max()),"input_tokens":tokens}
                elif mode=="EXACT_MATCH":
                    choice=next(j for j,o in enumerate(options) if f["labels"][o]==f["target"]);sensory=None
                else:choice=rng.randrange(2);sensory=None
                nxt=options[choice];c["route_steps"]+=1
                steps.append({"from":cur,"to":nxt,"selected_option":choice,"sensor":sensory,
                              "correct_local_choice":f["labels"][nxt]==f["target"]})
                cur=nxt
            reached=cur==f["terminal"]
            c["terminal_correct"]+=int(reached)
            # Do not hand the answer to the model when navigation failed.
            if reached:
                ids=ByteTokenizer.encode(f"Memory answer:{f['answer']}\nAnswer:",bos=True)
                logits,_=model(torch.tensor([ids]));last=logits[0,-1]
                c["native_forward_calls"]+=1;c["attention_pairs_upper_bound"]+=len(ids)**2
                c["native_answer_full_vocab_correct"]+=int(last.argmax()==48+f["answer"])
                c["native_answer_forced_correct"]+=int(last[[48,49]].argmax()==f["answer"])
            row={"task":i,"mode":mode,"graph_nodes":len(f["graph"]),"route":steps,"terminal_reached":reached,"parent_sha256":parent}
            row["sha256"]=seal(row);parent=row["sha256"];rows.append(row)
    return scores,rows

def run(out):
    torch.set_num_threads(2);torch.manual_seed(777)
    sha=sha256_file(PROMOTED);model,_=load_checkpoint(PROMOTED,expected_sha256=sha)
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    head,training=train(model)
    a,rows=evaluate(model,head,72000,64,16)
    b,large=evaluate(model,head,82000,64,4096)
    # Make scale trial a separately identified chain, not falsely continuous.
    assert sha256_file(PROMOTED)==sha
    out.mkdir(parents=True,exist_ok=False)
    path=out/"address-head.pt";torch.save({"state_dict":head.state_dict(),"checkpoint_sha256":sha},path)
    result={"schema":"janus.cognitive_nervous_system.r4","status":"SHADOW_ROUTER_EXAM_COMPLETE","checkpoint_sha256":sha,
      "candidate_head_sha256":sha256_file(path),"physical_context":model.config.context_length,"training":training,
      "test_small":a,"test_large":b,"test_seeds_disjoint_from_training":True,"test_label_vocabulary_shared":True,
      "synthetic_graph":True,"candidate_generation_external":True,"base_weights_updated":False,"production_admitted":False,
      "independent_blind_exam":False,"graph_construction_cost_excluded_from_attention_proxy":True,"external_model_calls":0,"paid_provider_calls":0}
    result["sha256"]=seal(result)
    (out/"receipt.json").write_text(json.dumps(result,indent=2,sort_keys=True))
    (out/"route-journal.json").write_text(json.dumps({"small":rows,"large":large},indent=2,sort_keys=True))
    print(json.dumps(result,sort_keys=True))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
