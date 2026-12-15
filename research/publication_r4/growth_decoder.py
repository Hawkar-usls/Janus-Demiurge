"""R4.8 positional decoder comparison; authored templates, no key loaded."""
import argparse,json,re,tempfile,time,random
from pathlib import Path
from efficiency import BASE,MODEL,digest,request,corpus,retrieve,adapt
from component_smoke import fetch
from typed import SCHEMA,verify,spec
def candidates(t,docs,paths):
    if t["intent"]=="calc":
        return [{"id":i,"start":m.start(),"end":m.end(),"literal":m[0]} for i,m in enumerate(re.finditer(r"\d+(?:\.\d+)? (?:W|min|h|L)\b",t["question"]))]
    out=[]
    for path in paths:
        for m in re.finditer(r"[^.]+\.",docs[path]["text"]):
            text=m[0].lstrip();start=m.end()-len(text)
            out.append(dict(id=len(out),source_id=docs[path]["id"],start=start,end=m.end(),literal=text))
    return out
def schema(t,c):
    index={"type":"integer","enum":[-1]+[z["id"] for z in c]}
    if t["intent"]=="calc":
        roles=["power","duration"] if t["question"].startswith("A device") else ["initial","loss","gain"]
        ex=["UNKNOWN","power*duration","power+duration"] if len(roles)==2 else ["UNKNOWN","initial-loss+gain","initial-gain+loss","initial+loss+gain"]
        props={k:index for k in roles};props["expression"]={"type":"string","enum":ex}
    else:props={"citation":index}
    return dict(type="object",properties=props,required=list(props),additionalProperties=False)
def positional(t,p,c,docs,paths):
    try:
        lookup={z["id"]:z for z in c}
        if t["intent"]=="calc":
            s=spec(t["question"])
            if s is None:return None,"HOLD_UNSUPPORTED",{}
            roles,_,_=s;cursor=0;bindings={}
            if set(p)!=set(roles)|{"expression"}:return None,"HOLD_SCHEMA",{}
            for role,literal in roles.items():
                start=t["question"].index(literal,cursor);cursor=start+len(literal)
                z=lookup[p[role]]
                if z["start"]!=start or z["end"]!=cursor:return None,"HOLD_POSITION",{}
                bindings[role]=z["literal"]
            a,g,_,e=verify(t,dict(bindings=bindings,expression=p["expression"]),docs,paths)
        else:
            if set(p)!={"citation"}:return None,"HOLD_SCHEMA",{}
            z=lookup[p["citation"]]
            a,g,_,e=verify(t,dict(source_id=z["source_id"],quote=z["literal"]),docs,paths)
        return a,g,e
    except (KeyError,TypeError,ValueError):return None,"HOLD_POSITION_OR_UNKNOWN",{}
def selftest():
    t=dict(intent="calc",question="A tank starts with 12 L, loses 5 L and gains 5 L. Find final volume in L.",options=dict(A="2",B="22",C="12"))
    c=candidates(t,{},[])
    p=dict(initial=0,loss=1,gain=2,expression="initial-loss+gain")
    assert positional(t,p,c,{},[])[0]=="C"
    assert positional(t,dict(p,loss=2,gain=1),c,{},[])[0] is None
    assert positional(t,dict(p,expression="initial-gain+loss"),c,{},[])[0] is None
    assert positional(t,dict(p,loss=-1),c,{},[])[0] is None
    print("R48_POSITION_CONTROLS_PASS 4/4",flush=True)
def run(t,docs,root,commit,mods,port):
    start=time.monotonic();row=dict(task_id=t["id"],status="OK");calls=[]
    try:
        paths=retrieve(t,docs)
        if t["intent"]=="source":
            m=re.search(r"record ([A-Z][0-9]+)\?",t["question"])
            paths=sorted(p for p,d in docs.items() if m and re.search(r"\b"+re.escape(m[1])+r"\b",d["text"]))
        if len(paths)>2:raise ValueError("RETRIEVAL_BOUND")
        packet,_,trace=adapt(t,paths,docs,root,commit,mods,"K-A")
        c=candidates(t,docs,paths)
        public=json.dumps({k:v for k,v in t.items() if k!="docs"},sort_keys=True)
        base="Task: "+public+"\nDocuments: "+packet
        def call(prompt,fmt):
            body=dict(model=MODEL,prompt=prompt,stream=False,keep_alive="5m",format=fmt,options=dict(temperature=0,seed=814,num_ctx=4096,num_predict=220,num_thread=2,num_gpu=0))
            r=request(port,"generate",body,timeout=max(1,120-(time.monotonic()-start)))
            calls.append(dict(request_sha256=digest(body),input_tokens=r["prompt_eval_count"],output_tokens=r["eval_count"],response=r["response"]))
            return json.loads(r["response"])
        prompt="Return JSON. For device use role names power and duration and expression power*duration if supported. For tank use roles initial, loss, gain. Bind roles to exact number and unit from question. For source give exact contiguous quote and source_id. UNKNOWN if missing. Unused fields empty. "+base
        p=call(prompt,SCHEMA);a,g,_,e=verify(t,p,docs,paths)
        row.update(first=p,first_decision=a,first_gate=g,first_evidence=e,trace=trace,candidates=c)
        p2=call("Select candidate IDs by semantic role, not by numerical equality. -1 if unsupported. Choose correct expression or UNKNOWN for calculation; for source select the original record sentence, not a later summary. "+base+"\nCandidates: "+json.dumps(c,sort_keys=True),schema(t,c))
        a2,g2,e2=positional(t,p2,c,docs,paths)
        row.update(second=p2,second_decision=a2,second_gate=g2,second_evidence=e2)
    except Exception as e:row.update(status="FAIL",error=type(e).__name__+":"+str(e)[:200])
    row.update(calls=calls,tokens=sum(c["input_tokens"]+c["output_tokens"] for c in calls),wall_seconds=time.monotonic()-start)
    if row["tokens"]>8192 or sum(c["output_tokens"] for c in calls)>1024 or row["wall_seconds"]>120:row["status"]="BUDGET_FAIL"
    return row
def main():
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--port",type=int,default=11436);p.add_argument("--out",type=Path);p.add_argument("--expected-digest");a=p.parse_args();selftest()
    if a.selftest:return
    tasks=json.loads((BASE/"growth_tasks.json").read_text());m=next(m for m in request(a.port,"tags")["models"] if m["name"]==MODEL)
    if m["digest"]!=a.expected_digest:raise RuntimeError("MODEL_DIGEST_MISMATCH")
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);root=tmp/"corpus";root.mkdir();mods={k:fetch(k,tmp) for k in ("memory","topa","aura","smotryashchiy")}
        docs,commit=corpus(tasks,root);random.Random(848).shuffle(tasks)
        with a.out.open("x",encoding="utf-8") as f:
            for t in tasks:
                row=run(t,docs,root,commit,mods,a.port);row.update(model_digest=m["digest"],task_hash=digest(tasks),corpus_commit=commit,pilot="R48_DEVELOPMENT_ONLY")
                f.write(json.dumps(row,sort_keys=True)+"\n");f.flush()
                print(t["id"],row["status"],row.get("first_decision"),row.get("second_decision"),row.get("second_gate"),flush=True)
    print("R48_COMPLETE",flush=True)
if __name__=="__main__":main()
