"""Offline neural engineering integrity head; no teacher admission or native promotion."""
import json, math, random, sys
from pathlib import Path
from tools.beacon_external_receiver import seal,check,sha
from tools.rubicon_lineage_r13 import inputs,cases,validate,baseline
HIST="ceb0c1db55c4901d7ca2cd160c5a2fb7dfe2d50ddb74174dc0db256d0530268c"
SEED=1302
STEPS=600
def save(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(seal(x),sort_keys=True,allow_nan=False)+"\n")
def read(p):
    x=json.loads(Path(p).read_bytes());check(x);return x
def features(rows,refs):
    seen=set();prev={};flags=[0]*6
    for x in rows:
        k=x["key"];p=prev.get(k)
        try:check(x)
        except ValueError:flags[0]=1
        if x["sha256"] in seen:flags[1]=1
        if x["source"]!=refs.get(k):flags[2]=1
        if x["seq"]!=(0 if p is None else p["seq"]+1) or x["parent"]!=(None if p is None else p["sha256"]):flags[3]=1
        if x["status"]!={0:"PROPOSAL_ONLY",1:"REVIEW_PENDING",2:"HOLD"}.get(x["seq"]):flags[4]=1
        seen.add(x["sha256"]);prev[k]=x
    if set(prev)!=set(refs) or any(x["seq"]<1 for x in prev.values()):flags[5]=1
    return flags
def prepare():
    refs,a=inputs()  # original pinned source and earlier advisory; text not included in dataset
    rejected=read("inputs/rejected/receipt.json")
    assert rejected["sha256"]==HIST and rejected["status"]=="HOLD_TEACHER_INTEGRITY" and rejected["teacher"]["questions"] is None
    keys=sorted(refs);random.Random(SEED).shuffle(keys)
    groups=[set(keys[:6]),set(keys[6:])]
    packets=[[],[]]
    for key,family,ledger,y in cases(refs):
        x=features(ledger,refs)
        assert validate(ledger,refs)==y
        i=0 if key in groups[0] else 1
        packets[i].append({"key":key,"family":family,"x":x,"y":int(y),"weak":int(baseline(ledger,refs)),"strong":int(validate(ledger,refs))})
    assert len(packets[0])==42 and len(packets[1])==28 and not groups[0]&groups[1]
    common={"schema":"janus.rubicon.r13d2.dataset.v1","source_advice_sha":a["sha256"],"rejected_teacher_sha":HIST,"teacher_admitted":False,"scope":"SYNTHETIC_LINEAGE_CORRUPTIONS_OF_REAL_PINNED_IDENTITIES"}
    save("train/data.json",{**common,"split":"train","rows":packets[0]})
    save("holdout/data.json",{**common,"split":"holdout","rows":packets[1]})
def initial():
    rng=random.Random(SEED)
    return {"w":[[rng.uniform(-.25,.25) for _ in range(6)] for _ in range(8)],"b":[0.]*8,"v":[rng.uniform(-.25,.25) for _ in range(8)],"c":0.}
def forward(m,x):
    h=[math.tanh(sum(w*z for w,z in zip(row,x))+b) for row,b in zip(m["w"],m["b"])]
    q=sum(a*b for a,b in zip(m["v"],h))+m["c"]
    return h,1/(1+math.exp(-max(-50,min(50,q))))
def train():
    d=read("train/data.json")
    assert d["split"]=="train" and d["teacher_admitted"] is False
    parent=initial();m=initial();rng=random.Random(SEED+1)
    pos=[r for r in d["rows"] if r["y"]==1];neg=[r for r in d["rows"] if r["y"]==0]
    for i in range(STEPS):
        r=rng.choice(pos if i%2==0 else neg);x=r["x"]
        h,p=forward(m,x);e=p-r["y"]
        dh=[e*v*(1-z*z) for v,z in zip(m["v"],h)]
        for j in range(8):
            m["v"][j]-=.05*e*h[j];m["b"][j]-=.05*dh[j]
            for k in range(6):m["w"][j][k]-=.05*dh[j]*x[k]
        m["c"]-=.05*e
    assert sha(parent)!=sha(m)
    for name,weights,steps in [("parent",parent,0),("offline",m,STEPS)]:
        save("weights/"+name+".json",{"schema":"janus.rubicon.r13d2.weights.v1","arm":name,"weights":weights,"steps":steps,"seed":SEED,"dataset":d["sha256"],"train_keys":sorted({r["key"] for r in d["rows"]}),"teacher_calls":0})
def evaluate():
    d=read("holdout/data.json");a=read("weights/parent.json");b=read("weights/offline.json")
    assert d["split"]=="holdout" and a["weights"]==initial() and a["steps"]==0 and b["steps"]==STEPS and a["dataset"]==b["dataset"] and a["train_keys"]==b["train_keys"] and not set(b["train_keys"])&{r["key"] for r in d["rows"]}
    assert sha(a["weights"])!=sha(b["weights"])
    rows=[]
    for r in d["rows"]:
        rows.append({**r,"parent":int(forward(a["weights"],r["x"])[1]>=.5),"offline":int(forward(b["weights"],r["x"])[1]>=.5)})
    scores={k:sum(r[k]==r["y"] for r in rows) for k in ("parent","offline","weak","strong")}
    wins=sum(r["parent"]!=r["y"] and r["offline"]==r["y"] for r in rows)
    losses=sum(r["parent"]==r["y"] and r["offline"]!=r["y"] for r in rows)
    report={"schema":"janus.rubicon.r13d2.receipt.v1","scope":d["scope"],"status":"HOLD_NO_ADMITTED_TEACHER","scores":scores,"n":len(rows),"rows":rows,"wins":wins,"losses":losses,"offline_steps":STEPS,"parent_sha":a["sha256"],"offline_sha":b["sha256"],"teacher_arm":None,"teacher_calls":0,"native_weights_changed":False,"native_retention_measured":False,"independent_snap":False,"billing_settled":False,"ipc":None,"gs_delta":0}
    save("report/result.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},sort_keys=True))
if __name__=="__main__":
    {"prepare":prepare,"train":train,"evaluate":evaluate}[sys.argv[1]]()
