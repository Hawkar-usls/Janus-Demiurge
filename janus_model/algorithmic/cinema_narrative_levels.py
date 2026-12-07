"""R2.2 restricted compiler: learn depth labels; abstain on malformed narratives.
No arbitrary execution, emotion inference, or native admission.
"""
import random
from tools.key_cat_log_daily import sha
def depths(events):
    stack=[];answers=[]
    for event in events:
        if type(event) is not list or len(event)!=2:return None
        op,i=event
        if type(i) is not int or i<0:return None
        if op=="ENTER":
            if i in stack:return None
            stack.append(i)
        elif op=="EXIT":
            if not stack or stack[-1]!=i:return None
            stack.pop()
        elif op=="OBSERVE":
            if i!=(stack[-1] if stack else 0):return None
            answers.append(len(stack))
        else:return None
    return None if stack or not answers else answers
def oracle(events):
    # Independent representation: recursive parse, not stack features.
    def parse(pos,ctx,depth):
        values=[]
        while pos<len(events):
            e=events[pos]
            if type(e) is not list or len(e)!=2 or type(e[1]) is not int or e[1]<0:raise ValueError()
            op,i=e;pos+=1
            if op=="EXIT":
                if not ctx or ctx[-1]!=i:raise ValueError()
                return pos,values
            if op=="ENTER":
                if i in ctx:raise ValueError()
                pos,v=parse(pos,ctx+(i,),depth+1);values+=v
            elif op=="OBSERVE":
                if i!=(ctx[-1] if ctx else 0):raise ValueError()
                values.append("ROOT" if depth==0 else "NESTED" if depth==1 else "DEEP")
            else:raise ValueError()
        if ctx:raise ValueError()
        return pos,values
    try:
        _,v=parse(0,(),0)
        return v if v else ["UNKNOWN"]
    except (ValueError,TypeError,IndexError,RecursionError):return ["UNKNOWN"]
def fit(rows):
    counts={}
    for e,y in rows:
        d=depths(e)
        if d is None:continue
        for n,label in zip(d,y):
            k=min(n,2);c=counts.setdefault(k,{})
            c[label]=c.get(label,0)+1
    if set(counts)!={0,1,2}:raise ValueError("missing depth class")
    return {str(k):max(v,key=v.get) for k,v in counts.items()}
def predict(e,m):
    d=depths(e)
    return ["UNKNOWN"] if d is None else [m.get(str(min(n,2)),"UNKNOWN") for n in d]
def baseline(e):
    d=depths(e)
    return ["UNKNOWN"] if d is None else ["ROOT" if n==0 else "NESTED" for n in d]
def cases(seed,n,maxdepth,seen):
    rng=random.Random(seed);out=[]
    while len(out)<n:
        e=[];k=rng.randint(1,maxdepth);ids=rng.sample(range(1,1000000),k)
        e.append(["OBSERVE",0])
        for i in ids:
            e.extend([["ENTER",i],["OBSERVE",i]])
        for i in reversed(ids):e.append(["EXIT",i])
        if rng.random()<.25:e[rng.randrange(len(e))]=["EXIT",9999999]
        key=sha(e)
        if key in seen:continue
        seen.add(key);out.append((e,oracle(e)))
    return out
def score(rows,fn):
    return {"n":len(rows),"correct":sum(fn(e)==y for e,y in rows)}
def exam():
    seen=set();train=cases(2201,320,3,seen);test=cases(2202,400,7,seen);m=fit(train)
    return {"model":m,"train_count":len(train),"holdout_count":len(test),"train_sha256":sha(train),"holdout_sha256":sha(test),"learned":score(test,lambda e:predict(e,m)),"baseline":score(test,baseline),"scope":"synthetic explicit narrative nesting, not actual scene interpretation"}
