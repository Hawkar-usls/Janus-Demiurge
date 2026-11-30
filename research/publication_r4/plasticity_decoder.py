"""R4.7 decoder intervention and prospective utility pilot, authored development only."""
import argparse,json,re,tempfile,time
from pathlib import Path
from efficiency import BASE,MODEL,digest,request,corpus,retrieve,adapt
from component_smoke import fetch,CONTRACT
from typed import verify,SCHEMA
def closed_schema(t):
    # Only syntax/role names are constrained, never correct values or answer.
    roles=["power","duration"] if t["question"].startswith("A device") else ["initial","loss","gain"]
    props={"answer":{"type":"string","enum":["A","B","C","UNKNOWN"]}}
    if t["intent"]=="calc":
        props.update(expression={"type":"string"},bindings={"type":"object","properties":{r:{"type":"string"} for r in roles},"required":roles,"additionalProperties":False})
    else:props.update(source_id={"type":"string"},quote={"type":"string"})
    return {"type":"object","properties":props,"required":list(props),"additionalProperties":False}
def quality(a,k):return int(a==k)
def features(gate):
    if gate.startswith(("TYPED_GROUNDED","SOURCE_SPAN")):return "admitted"
    if gate in ("HOLD_MISSING_OR_UNSUPPORTED","HOLD_MISSING_OR_CONFLICTING_SOURCE","HOLD_OPTION","HOLD_UNSUPPORTED"):return "structural_hold"
    return "repairable"
def train(rows,key):
    stats={k:{"n":0,"gain":0,"harm":0} for k in ("admitted","structural_hold","repairable")}
    for r in rows:
        if r["status"]!="OK":continue
        s=stats[features(r["first_gate"])];s["n"]+=1
        change=quality(r["second_decision"],key[r["task_id"]])-quality(r["first_decision"],key[r["task_id"]])
        s["gain"]+=int(change>0);s["harm"]+=int(change<0)
    return stats
def predict(stats,gate):
    s=stats[features(gate)]
    # Dirichlet(1,1,1) smoothing of gain/harm/no-change; small-sample score, NOT calibrated.
    gain=(s["gain"]+1)/(s["n"]+3);harm=(s["harm"]+1)/(s["n"]+3)
    benefit=gain-harm
    return {"group":features(gate),"n":s["n"],"gain_estimate":gain,"harm_estimate":harm,"expected_correctness_change":benefit,"choose":s["n"]>=2 and benefit>0.20}
def run(t,docs,root,commit,mods,port,stats=None):
    start=time.monotonic();calls=[];row={"task_id":t["id"],"split":t["split"],"status":"OK"}
    try:
        paths=retrieve(t,docs)
        if t["intent"]=="source":
            m=re.search(r"record ([A-Z][0-9]+)\?",t["question"])
            paths=sorted(p for p,d in docs.items() if m and re.search(r"\b"+re.escape(m[1])+r"\b",d["text"]))
        if len(paths)>2:raise ValueError("RETRIEVAL_BOUND")
        packet,_,trace=adapt(t,paths,docs,root,commit,mods,"K-A")
        task={k:v for k,v in t.items() if k not in ("docs","split")}
        prompt="Return JSON. Device: use role names power and duration and expression power*duration if supported by the question. Tank: use roles initial, loss, gain and an expression with those names. Bind each role to its exact number and unit substring, not converted values. Source: source_id and contiguous exact quote of the original fact. If missing choose UNKNOWN. Unused fields empty. Task: "+json.dumps(task,sort_keys=True)+"\nDocuments: "+packet
        def call(schema):
            body=dict(model=MODEL,prompt=prompt,stream=False,keep_alive="5m",format=schema,options=dict(temperature=0,seed=814,num_ctx=4096,num_predict=220,num_thread=2,num_gpu=0))
            r=request(port,"generate",body,timeout=max(1,120-(time.monotonic()-start)))
            calls.append(dict(request_sha256=digest(body),input_tokens=r["prompt_eval_count"],output_tokens=r["eval_count"],response=r["response"]))
            return json.loads(r["response"])
        p=call(SCHEMA);a,g,_,e=verify(t,p,docs,paths)
        row.update(first=p,first_decision=a,first_gate=g,first_evidence=e,trace=trace)
        if stats is not None:
            row["prediction_before_second"]=predict(stats,g)
            row["training_stats_hash"]=digest(stats)
            # Persist prediction before asking the model for the outcome.
            print("PREDICT_BEFORE_SECOND",t["id"],json.dumps(row["prediction_before_second"],sort_keys=True),flush=True)
        p2=call(closed_schema(t));a2,g2,_,e2=verify(t,p2,docs,paths)
        row.update(second=p2,second_decision=a2,second_gate=g2,second_evidence=e2)
        if stats is not None:row["policy_decision"]=a2 if row["prediction_before_second"]["choose"] else a
    except Exception as e:row.update(status="FAIL",error=type(e).__name__+":"+str(e)[:200])
    row.update(calls=calls,tokens=sum(c["input_tokens"]+c["output_tokens"] for c in calls),wall_seconds=time.monotonic()-start)
    if row["tokens"]>8192 or sum(c["output_tokens"] for c in calls)>1024 or row["wall_seconds"]>120:row["status"]="BUDGET_FAIL"
    return row
def main():
    p=argparse.ArgumentParser();p.add_argument("--port",type=int,default=11436);p.add_argument("--out",type=Path,required=True);p.add_argument("--expected-digest",required=True);a=p.parse_args()
    tasks=json.loads((BASE/"plasticity_tasks.json").read_text());key=json.loads((BASE/"plasticity_fit_key.json").read_text())
    assert set(key)=={t["id"] for t in tasks if t["split"]=="fit"}
    m=next(m for m in request(a.port,"tags")["models"] if m["name"]==MODEL)
    if m["digest"]!=a.expected_digest:raise RuntimeError("MODEL_DIGEST_MISMATCH")
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);root=tmp/"corpus";root.mkdir()
        mods={k:fetch(k,tmp) for k in ("memory","topa","aura","smotryashchiy")}
        docs,commit=corpus(tasks,root);fit=[];stats=None
        with a.out.open("x",encoding="utf-8") as f:
            for t in tasks:
                if t["split"]=="test" and stats is None:
                    stats=train(fit,key);print("FROZEN_PREDICTOR",json.dumps(stats,sort_keys=True),flush=True)
                row=run(t,docs,root,commit,mods,a.port,stats);row.update(model_digest=m["digest"],task_hash=digest(tasks),corpus_commit=commit,pilot="R47_DEVELOPMENT_ONLY")
                if t["split"]=="fit":fit.append(row)
                f.write(json.dumps(row,sort_keys=True)+"\n");f.flush()
                print(t["id"],row["status"],row.get("first_gate"),row.get("second_gate"),row.get("first_decision"),row.get("second_decision"),flush=True)
    print("R47_COMPLETE",flush=True)
if __name__=="__main__":main()
