"""R3 controlled graph navigation with native neural topography.

Synthetic tasks, true native checkpoint, no weight updates or production admission.
Graph navigation success and neural answer success are deliberately separate.
"""
import argparse
import json
import hashlib
import math
import random
from collections import Counter,defaultdict
from pathlib import Path
import torch
from janus_model.model import ByteTokenizer
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint
from janus_model.cognitive_innervation_r2 import measure,seal

def fixture(seed, distractors=30):
    rng=random.Random(seed)
    root="R"
    route=["R","M"+str(rng.randrange(1000000)),"E"+str(rng.randrange(1000000))]
    # Randomize IDs and insertion order; the answer is independent of IDs.
    answer=rng.randrange(2)
    graph={root:[route[1]],route[1]:[route[2]],route[2]:[]}
    data={root:"Next:"+route[1],route[1]:"Next:"+route[2],route[2]:"Answer:"+str(answer)}
    for i in range(distractors):
        k="D"+str(i)
        graph[k]=[]
        data[k]="Answer:"+str(rng.randrange(2))
    order=list(graph);rng.shuffle(order)
    return graph,data,route,answer,order

def select(graph,root,order,budget,mode):
    if not 1<=budget<=8:raise ValueError("PAGE_BUDGET")
    if mode=="GRAPH":
        ids=[];queue=[root];seen={root}
        while queue and len(ids)<budget:
            key=queue.pop(0);ids.append(key)
            # At most 16 edges examined for a node, bounded fixture.
            for nxt in graph[key][:16]:
                if nxt not in seen:
                    queue.append(nxt);seen.add(nxt)
        return ids
    if mode=="FLAT":return [root]+[x for x in order if x!=root][:budget-1]
    raise ValueError("MODE")

def native_ids(text,window):
    ids=ByteTokenizer.encode("Memory:"+text+"\nAnswer:",bos=True)
    if len(ids)>window:raise ValueError("PAGE_OVERFLOW")
    return ids

@torch.no_grad()
def read_page(model,text,checkpoint):
    ids=native_ids(text,model.config.context_length)
    topo=measure(model,ids,checkpoint)
    # measure() already ran native forward; this independent readout pass is
    # explicitly counted in the cost, including its full context.
    logits,_=model(torch.tensor([ids]))
    last=logits[0,-1]
    topo["forced_answer"]=int(last[[48,49]].argmax())
    topo["greedy_answer_token"]=int(last.argmax())
    topo["forward_passes"]=2
    topo["attention_pair_upper_bound"]*=2
    return topo

def experiment(model,checkpoint,n=32,budget=3):
    aggregate={m:Counter() for m in ("GRAPH","FLAT")}
    journal=[]
    parent=None
    for i in range(n):
        graph,data,route,answer,order=fixture(83711+i)
        for mode in aggregate:
            ids=select(graph,"R",order,budget,mode)
            if len(ids)!=budget:raise RuntimeError("UNEQUAL_PAGE_BUDGET")
            rows=[]
            # No answer-dependent early stopping or oracle choosing the last page.
            for key in ids:
                signal=read_page(model,data[key],checkpoint)
                rows.append({"address":key,"source_sha256":hashlib.sha256(data[key].encode()).hexdigest(),
                             "topography":signal})
            retrieved=route[-1] in ids
            native=rows[-1]["topography"]
            c=aggregate[mode]
            c["tasks"]+=1;c["correct_source_retrieval"]+=int(retrieved)
            c["native_forced_correct"]+=int(native["forced_answer"]==answer)
            c["native_full_vocab_correct"]+=int(native["greedy_answer_token"]==48+answer)
            c["grounded_native_forced_correct"]+=int(retrieved and ids[-1]==route[-1] and native["forced_answer"]==answer)
            c["grounded_native_full_vocab_correct"]+=int(retrieved and ids[-1]==route[-1] and native["greedy_answer_token"]==48+answer)
            c["forward_passes"]+=sum(r["topography"]["forward_passes"] for r in rows)
            c["attention_pairs_upper_bound"]+=sum(r["topography"]["attention_pair_upper_bound"] for r in rows)
            record={"task_id":i,"mode":mode,"graph_source_retrieved":retrieved,"expected_answer":answer,
                    "pages":rows,"parent_sha256":parent}
            record["sha256"]=seal(record);parent=record["sha256"];journal.append(record)
    return {k:dict(v) for k,v in aggregate.items()},journal

def forecast(train,test):
    transitions=defaultdict(Counter)
    global_next=Counter()
    for a,b in train:transitions[a][b]+=1;global_next[b]+=1
    def top(c):return min(c,key=lambda x:(-c[x],x)) if c else None
    fallback=top(global_next)
    hit=base=unknown=0
    for a,b in test:
        pred=top(transitions.get(a,{}))
        unknown+=int(pred is None)
        hit+=int(pred==b)
        base+=int(fallback==b)
    return {"train_count":len(train),"test_count":len(test),"transition_hits":hit,"frequency_baseline_hits":base,"unknown":unknown,
            "synthetic_transition_data":True}

def run(out,n):
    if not 1<=n<=64:raise ValueError("TASK_BUDGET")
    torch.set_num_threads(2)
    sha=sha256_file(PROMOTED)
    model,_=load_checkpoint(PROMOTED,expected_sha256=sha)
    model.eval()
    scores,journal=experiment(model,sha,n)
    # Prospective, disjoint transition stream; deliberately synthetic.
    rng=random.Random(721)
    def stream(n):
        return [(a:=rng.randrange(5),(a+1)%5 if rng.random()<.8 else rng.randrange(5)) for _ in range(n)]
    pred=forecast(stream(200),stream(100))
    if sha256_file(PROMOTED)!=sha:raise RuntimeError("CHECKPOINT_DRIFT")
    result={"schema":"janus.cognitive_proprioception.r3","status":"CONTROLLED_NATIVE_GRAPH_CANARY",
            "checkpoint_sha256":sha,"physical_context":model.config.context_length,"scores":scores,
            "forecast":pred,"journal":journal,"graph_tasks_synthetic":True,"graph_routes_are_external":True,
            "neural_autonomous_navigation":False,"production_admitted":False,"weights_updated":False,
            "external_model_calls":0,"paid_provider_calls":0}
    result["sha256"]=seal(result)
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,sort_keys=True)
    print(json.dumps({k:v for k,v in result.items() if k!="journal"},sort_keys=True))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--tasks",type=int,default=32)
    a=p.parse_args();run(a.out,a.tasks)
