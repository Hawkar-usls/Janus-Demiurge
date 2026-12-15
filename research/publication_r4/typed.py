"""R4.6 typed grounding. Authored templates only; not general semantic parsing."""
import argparse,ast,json,re,tempfile,time,random
from fractions import Fraction
from pathlib import Path
from efficiency import BASE,MODEL,digest,request,corpus,retrieve,adapt
from component_smoke import fetch,CONTRACT
from grounding import option
N=r"(\d+(?:\.\d+)?)"
def spec(q):
    m=re.fullmatch(rf"A device uses {N} W for {N} (min|h)\. Find energy in Wh\.",q)
    if m:
        a,b,u=m.groups()
        return {"power":a+" W","duration":b+" "+u},"power*duration",{"power":Fraction(a),"duration":Fraction(b)/(60 if u=="min" else 1)}
    m=re.fullmatch(rf"A tank starts with {N} L, loses {N} L and gains {N} L\. Find final volume in L\.",q)
    if m:
        a,b,c=m.groups()
        return {"initial":a+" L","loss":b+" L","gain":c+" L"},"initial-loss+gain",{"initial":Fraction(a),"loss":Fraction(b),"gain":Fraction(c)}
    return None
def structural(expr):
    if not isinstance(expr,str) or len(expr)>100:raise ValueError("expression")
    def walk(n):
        if isinstance(n,ast.Name):return ("role",n.id)
        if not isinstance(n,ast.BinOp) or not isinstance(n.op,(ast.Mult,ast.Add,ast.Sub)):raise ValueError("operator")
        a,b=walk(n.left),walk(n.right);op=type(n.op).__name__
        return (op,*sorted([a,b],key=repr)) if op in ("Mult","Add") else (op,a,b)
    return walk(ast.parse(expr,mode="eval").body)
def verify(t,p,docs,paths):
    try:
        if t["intent"]=="calc":
            s=spec(t["question"])
            if s is None:return None,"HOLD_MISSING_OR_UNSUPPORTED",False,{}
            bindings,expr,vals=s
            if p["bindings"]!=bindings:return None,"HOLD_ROLE_UNIT_BINDING",True,{}
            if structural(p["expression"])!=structural(expr):return None,"HOLD_SEMANTIC_EXPRESSION",True,{}
            val=vals["power"]*vals["duration"] if "power" in vals else vals["initial"]-vals["loss"]+vals["gain"]
            a=option(t,val)
            if a is None:return None,"HOLD_OPTION",False,{}
            # Role spans anchored by template capture; duplicate literal spans remain separate roles.
            spans=[]
            q=t["question"];cursor=0
            for role,literal in bindings.items():
                at=q.index(literal,cursor);cursor=at+len(literal)
                spans.append({"role":role,"literal":literal,"start":at,"end":cursor,"normalized":str(vals[role])})
            return a,"TYPED_GROUNDED",False,{"bindings":spans,"result":str(val)}
        m=re.fullmatch(r"What value is printed in the original record ([A-Z][0-9]+)\?",t["question"])
        if not m:return None,"HOLD_UNSUPPORTED",False,{}
        pat=r"Original record "+re.escape(m[1])+r": value (\d+) units\."
        found=[]
        for path in paths:
            for x in re.finditer(pat,docs[path]["text"]):
                found.append((path,x))
        if len(found)!=1:return None,"HOLD_MISSING_OR_CONFLICTING_SOURCE",False,{}
        path,x=found[0];doc=docs[path];quote=p["quote"]
        if p["source_id"]!=doc["id"] or not quote or len(quote)>500:return None,"HOLD_CITATION",True,{}
        spans=[z for z in re.finditer(re.escape(quote),doc["text"]) if z.start()<=x.start() and z.end()>=x.end()]
        if len(spans)!=1:return None,"HOLD_CITATION",True,{}
        a=option(t,Fraction(x[1]))
        if a is None:return None,"HOLD_OPTION",False,{}
        return a,"SOURCE_SPAN_NOT_WORLD_TRUTH",False,{"source_id":doc["id"],"quote_span":[spans[0].start(),spans[0].end()],"fact_span":[x.start(),x.end()],"document_digest":digest(doc)}
    except (KeyError,TypeError,ValueError,SyntaxError,AttributeError,ZeroDivisionError):
        return None,"HOLD_INVALID_PROPOSAL",True,{}
SCHEMA={"type":"object","properties":{"answer":{"type":"string","enum":["A","B","C","UNKNOWN"]},"expression":{"type":"string"},"bindings":{"type":"object","additionalProperties":{"type":"string"}},"source_id":{"type":"string"},"quote":{"type":"string"}},"required":["answer","expression","bindings","source_id","quote"],"additionalProperties":False}
def selftest():
    t=dict(intent="calc",question="A device uses 24 W for 30 min. Find energy in Wh.",options=dict(A="720",B="12",C="48"))
    valid={"expression":"power*duration","bindings":{"power":"24 W","duration":"30 min"}}
    controls=[(valid,"B"),(dict(valid,expression="duration*power"),"B"),(dict(valid,expression="12"),None),(dict(valid,bindings={"power":"24 W","duration":"30 h"}),None),(dict(valid,expression="power+duration"),None),(dict(valid,bindings={"power":"30 min","duration":"24 W"}),None)]
    for p,w in controls:assert verify(t,p,{},[])[0]==w
    t=dict(intent="calc",question="A tank starts with 9 L, loses 2 L and gains 2 L. Find final volume in L.",options=dict(A="9",B="5",C="13"))
    p={"expression":"initial-loss+gain","bindings":{"initial":"9 L","loss":"2 L","gain":"2 L"}}
    assert verify(t,p,{},[])[0]=="A"
    assert verify(t,dict(p,expression="initial-gain+loss"),{},[])[0] is None
    assert verify(dict(t,question="Missing operands."),p,{},[])[0] is None
    t=dict(intent="source",question="What value is printed in the original record C29?",options=dict(A="26",B="62",C="60"))
    f="Original record C29: value 62 units."
    d={"id":"primary","text":"Header. "+f+" Unreplicated."};c={"id":"copy","text":"Later summary C29: value 26 units."}
    for quote,sid,ds,w in [(f,"primary",{"p":d},"B"),(d["text"],"primary",{"p":d},"B"),(f+" Unreplicated.","primary",{"p":d},"B"),(f+" Fabricated.","primary",{"p":d},None),("62","primary",{"p":d},None),(f,"copy",{"p":d,"c":c},None),(f,"primary",{"c":c},None),(f,"primary",{"p":d,"x":{"id":"x","text":"Original record C29: value 26 units."}},None)]:
        assert verify(t,dict(quote=quote,source_id=sid),ds,list(ds))[0]==w
    print("R46_TYPED_CONTROLS_PASS 17/17",flush=True)
def run(t,docs,root,commit,mods,port):
    start=time.monotonic();row=dict(task_id=t["id"],intent=t["intent"],status="OK");calls=[]
    try:
        paths=retrieve(t,docs)
        if t["intent"]=="source":
            m=re.search(r"record ([A-Z][0-9]+)\?",t["question"])
            paths=sorted(p for p,d in docs.items() if m and re.search(r"\b"+re.escape(m[1])+r"\b",d["text"]))
        if len(paths)>2:raise ValueError("RETRIEVAL_BOUND")
        packet,_,trace=adapt(t,paths,docs,root,commit,mods,"K-A")
        prompt="Answer the task in JSON. For device use expression with roles power and duration. For tank use roles initial, loss, gain. Bind each role to the exact number and unit substring from question (e.g. 12 W). Do not substitute literal numbers into expression. For source cite exact contiguous text including complete original fact and source_id. If missing choose UNKNOWN. Unused fields empty. Task: "+json.dumps({k:v for k,v in t.items() if k!="docs"},sort_keys=True)+"\nDocuments: "+packet
        def call(prompt):
            body=dict(model=MODEL,prompt=prompt,stream=False,keep_alive="5m",format=SCHEMA,options=dict(temperature=0,seed=814,num_ctx=4096,num_predict=220,num_thread=2,num_gpu=0))
            x=request(port,"generate",body,timeout=max(1,120-(time.monotonic()-start)))
            calls.append(dict(request_sha256=digest(body),input_tokens=x["prompt_eval_count"],output_tokens=x["eval_count"],response=x["response"]))
            return json.loads(x["response"])
        p=call(prompt);a,s,eligible,e=verify(t,p,docs,paths)
        row.update(first=p,first_decision=a,first_gate=s,first_evidence=e,predicted_retry=eligible,trace=trace)
        # All cases get a second call to measure the counterfactual benefit of a frozen gate.
        # The eligibility prediction is made BEFORE this call. Never use key.
        p2=call(prompt+"\nReview your response. Verification status of first response: "+s+". Return grounded roles or verbatim quote. Do not invent missing facts.")
        a2,s2,_,e2=verify(t,p2,docs,paths)
        row.update(second=p2,second_decision=a2,second_gate=s2,second_evidence=e2,selective_decision=a2 if eligible else a,always_retry_decision=a2)
    except Exception as e:row.update(status="FAIL",error=type(e).__name__+":"+str(e)[:200])
    row.update(calls=calls,tokens=sum(x["input_tokens"]+x["output_tokens"] for x in calls),wall_seconds=round(time.monotonic()-start,6))
    if row["tokens"]>8192 or sum(x["output_tokens"] for x in calls)>1024 or row["wall_seconds"]>120:row["status"]="BUDGET_FAIL"
    return row
def main():
    p=argparse.ArgumentParser();p.add_argument("--selftest",action="store_true");p.add_argument("--port",type=int,default=11436);p.add_argument("--out",type=Path);p.add_argument("--expected-digest");a=p.parse_args();selftest()
    if a.selftest:return
    tasks=json.loads((BASE/"typed_tasks.json").read_text());m=next(m for m in request(a.port,"tags")["models"] if m["name"]==MODEL)
    if m["digest"]!=a.expected_digest:raise RuntimeError("MODEL_DIGEST_MISMATCH")
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);root=tmp/"corpus";root.mkdir()
        mods={k:fetch(k,tmp) for k in ("memory","topa","aura","smotryashchiy")}
        docs,commit=corpus(tasks,root);random.Random(846).shuffle(tasks)
        with a.out.open("x",encoding="utf-8") as f:
            for t in tasks:
                row=run(t,docs,root,commit,mods,a.port);row.update(model_digest=m["digest"],task_hash=digest(tasks),corpus_commit=commit,pilot="R46_DEVELOPMENT_ONLY")
                f.write(json.dumps(row,sort_keys=True)+"\n");f.flush()
                print(t["id"],row["status"],row.get("first_gate"),row.get("second_gate"),row.get("selective_decision"),row["tokens"],flush=True)
    print("R46_DEVELOPMENT_COMPLETE",flush=True)
if __name__=="__main__":main()
