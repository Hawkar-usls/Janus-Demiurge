"""R23: typed-context composition of two bounded CINEMA adapters.
Synthetic structured observations only. No emotional inference or film viewing.
"""
import random
from fractions import Fraction
from tools.key_cat_log_daily import sha
from janus_model.algorithmic import cinema_interaction as rate,cinema_narrative_levels as level

def contexts(events):
    s=[];out=[]
    for op,i in events:
        if op=="ENTER":s.append(i)
        elif op=="EXIT":s.pop()
        elif op=="OBSERVE":out.append(tuple(s))
    return out

def joint(row,rm,lm,mode="COMPOSED"):
    labels=level.predict(row["events"],lm)
    if labels==["UNKNOWN"]:return "UNKNOWN"
    a,b=row["pair"];ctx=contexts(row["events"])
    if not (0<=a<len(ctx) and 0<=b<len(ctx)):return "UNKNOWN"
    if mode=="COMPOSED" and ctx[a]!=ctx[b]:return "UNKNOWN"
    if mode=="DEPTH_ONLY" and labels[a]!=labels[b]:return "UNKNOWN"
    if mode=="RAW_COUNTS":return rate.raw_baseline(row["rate"])
    return rate.predict(row["rate"],rm)

def cases(seed,n):
    rng=random.Random(seed);out=[]
    for category in ("ROOT","SAME_NESTED","SIBLING","DIFFERENT_DEPTH","INVALID","INCOMPLETE"):
        for _ in range(n):
            x,y,z=rng.sample(range(1,10000000),3)
            # OBSERVE indices: root=0, child x=1, deep z=2, child x=3, sibling y=4, root=5
            e=[["OBSERVE",0],["ENTER",x],["OBSERVE",x],["ENTER",z],["OBSERVE",z],["EXIT",z],["OBSERVE",x],["EXIT",x],["ENTER",y],["OBSERVE",y],["EXIT",y],["OBSERVE",0]]
            pairs={"ROOT":[0,5],"SAME_NESTED":[1,3],"SIBLING":[1,4],"DIFFERENT_DEPTH":[1,2],"INVALID":[0,5],"INCOMPLETE":[1,3]}
            a,b=rng.randint(21,120),rng.randint(21,120)
            c,d=rng.randint(0,2*a),rng.randint(0,2*b)
            r={"before":c,"after":d,"before_minutes":a,"after_minutes":b,"comparable":True,"complete":True}
            if category=="INVALID":e[7]=["EXIT",y]
            if category=="INCOMPLETE":r["complete"]=False
            delta=Fraction(d,b)-Fraction(c,a)
            expected="UNKNOWN" if category not in ("ROOT","SAME_NESTED") else "INCREASE" if delta>Fraction(1,10) else "DECREASE" if delta<Fraction(-1,10) else "STABLE"
            out.append(({"events":e,"pair":pairs[category],"rate":r},expected,category))
    rng.shuffle(out)
    return out

def score(rows,fn):
    by={}
    for r,y,k in rows:
        v=by.setdefault(k,{"n":0,"correct":0,"false_release":0})
        p=fn(r);v["n"]+=1;v["correct"]+=int(p==y);v["false_release"]+=int(y=="UNKNOWN" and p!="UNKNOWN")
    return {"n":len(rows),"correct":sum(x["correct"] for x in by.values()),"false_release":sum(x["false_release"] for x in by.values()),"by_case":by}

def exam(rm,lm):
    rows=cases(23017,120)
    out={m:score(rows,lambda r:joint(r,rm,lm,m)) for m in ("COMPOSED","DEPTH_ONLY","RAW_COUNTS")}
    return {"metrics":out,"holdout_sha256":sha(rows),"scope":"synthetic structured context and rate transfer; case families independently specified, not independent external SNAP"}
