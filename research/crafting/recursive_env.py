"""R1 two-domain state-transition curriculum and environment.
Oracle is used only to construct training labels and post-hoc reference scores.
At rollout, a chosen action is executed, never repaired or selected by a solver.
"""
import math,random,copy
from exam import random_case,catalog_case,LEVELS
from oracle import solve

def craft_case(rng,level,held=False):
    return random_case(rng,level,held)
def inquiry_case(rng,held=False):
    arity=rng.choice([3,4] if held else [2,3])
    vals=list(range(2**arity));rng.shuffle(vals)
    # Vary population so that question utility need not always tie.
    vals=vals[:rng.randint(2**(arity-1)+1,len(vals))]
    table=[[int((v>>j)&1) for j in range(arity)] for v in vals]
    return {"table":table,"secret":rng.randrange(len(vals)),"arity":arity,"order":rng.sample(list(range(arity+len(vals))),arity+len(vals))}
def initialize(domain,case):
    if domain=="craft":
        names=case["names"];rs={r["name"]:r for r in case["recipes"]}
        return {"domain":domain,"case":case,"names":names,"rs":rs,
                "demand":{n:case["goals"].get(n,0) for n in names},"done":set(),"actions":[],"failed":False}
    return {"domain":domain,"case":case,"remaining":list(range(len(case["table"]))),"asked":set(),"actions":[],"failed":False,"guess":None}
def encode(s):
    # 5 inherited channels, 4 new state/type channels. No target quantity,
    # topological rank, optimal question, secret or future outcome.
    if s["domain"]=="craft":
        names=s["names"];idx={n:i for i,n in enumerate(names)};rs=s["rs"];N=len(names)
        x=[];z=[];edges=[[0.]*N for _ in names];allowed=[]
        for i,n in enumerate(names):
            r=rs.get(n);stock=s["case"]["stock"].get(n,0)
            x.append([float(r is not None),math.log1p(s["demand"][n]),math.log1p(stock),math.log1p(r["yield"] if r else 0),math.log1p(r["mp"] if r else 0)])
            z.append([float(n in s["done"]),0.,float(r is None),0.]);allowed.append(n not in s["done"])
            if r:
                for k,v in r["ingredients"].items():edges[i][idx[k]]=float(v)
        return x,z,edges,allowed
    c=s["case"];a=c["arity"];order=c["order"];idx={n:i for i,n in enumerate(order)};N=len(order)
    x=[];z=[];edges=[[0.]*N for _ in order];allowed=[]
    for i,n in enumerate(order):
        prop=n<a;active=(not prop and n-a in s["remaining"]);asked=prop and n in s["asked"]
        x.append([float(prop),math.log1p(int(active)),math.log1p(int(asked)),0.,0.])
        z.append([float(asked),1.,float(not prop),float(active)])
        # Repeat questions remain available, making repetition measurable.
        allowed.append(True)
        if prop:
            for k,t in enumerate(c["table"]):edges[i][idx[a+k]]=1.+t[n]
    return x,z,edges,allowed
def advance(s,index,quantity):
    if s["domain"]=="craft":
        n=s["names"][index];r=s["rs"].get(n)
        if n in s["done"] or quantity<0 or quantity>10**7:s["failed"]=True;return 0.,0.
        s["done"].add(n);s["actions"].append([n,int(quantity)])
        if r:
            for k,v in r["ingredients"].items():
                if k in s["done"] and quantity*v:s["failed"]=True
                s["demand"][k]+=quantity*v
        # Forecast target is subsequent pending demand; environment is not
        # allowed to replace or round the network's predicted craft quantity.
        return math.log1p(sum(v for k,v in s["demand"].items() if k not in s["done"])),0.
    c=s["case"];n=c["order"][index];a=c["arity"]
    if n>=a:
        s["guess"]=n-a;s["actions"].append(["guess",n-a]);return math.log1p(len(s["remaining"])),0.
    if n in s["asked"]:
        s["failed"]=True;s["actions"].append(["repeat",n]);return math.log1p(len(s["remaining"])),0.
    y=c["table"][c["secret"]][n];old=len(s["remaining"])
    s["remaining"]=[k for k in s["remaining"] if c["table"][k][n]==y];s["asked"].add(n)
    s["actions"].append(["ask",n,y,old,len(s["remaining"])])
    if len(s["remaining"])==old:s["failed"]=True
    return math.log1p(len(s["remaining"])),float(y)
def finished(s):
    return s["failed"] or (len(s["done"])==len(s["names"]) if s["domain"]=="craft" else s["guess"] is not None)
def teacher(domain,case):
    s=initialize(domain,case);rows=[]
    if domain=="craft":
        plan=solve(case["recipes"],case["goals"],case["stock"],case["prices"])
        order=list(reversed(plan["execution_order"]));order+=sorted(set(s["names"])-set(order))
        for n in order:
            i=s["names"].index(n);q=plan["clicks"].get(n,plan["buy"].get(n,0));obs=encode(s)
            future,y=advance(s,i,q);rows.append((obs,i,q,future,y,0.))
        assert not s["failed"]
    else:
        c=case;a=c["arity"]
        while len(s["remaining"])>1:
            def entropy(j):
                p=sum(c["table"][k][j] for k in s["remaining"])/len(s["remaining"])
                return -p*math.log2(p)-(1-p)*math.log2(1-p) if 0<p<1 else 0.
            j=max((k for k in range(a) if k not in s["asked"]),key=entropy)
            assert entropy(j)>0
            prob=sum(c["table"][k][j] for k in s["remaining"])/len(s["remaining"])
            i=c["order"].index(j);obs=encode(s);future,y=advance(s,i,0)
            rows.append((obs,i,0,future,prob,1.))
        i=c["order"].index(a+c["secret"]);obs=encode(s);future,y=advance(s,i,0)
        rows.append((obs,i,0,future,0.,0.))
    return rows
def score(s):
    if s["domain"]=="craft":
        c=s["case"];plan=solve(c["recipes"],c["goals"],c["stock"],c["prices"])
        target={n:plan["clicks"].get(n,plan["buy"].get(n,0)) for n in s["names"]}
        actual=dict(s["actions"])
        exact=not s["failed"] and actual==target
        return {"exact":exact,"target":target,"actual":actual,"failed":s["failed"],
                "correct_quantities":sum(actual.get(n)==q for n,q in target.items()),"quantities":len(target)}
    c=s["case"];return {"exact":not s["failed"] and s["remaining"]==[c["secret"]] and s["guess"]==c["secret"],
      "resolved":not s["failed"] and s["remaining"]==[c["secret"]],"guess":s["guess"],"target":c["secret"],"remaining":s["remaining"],"failed":s["failed"]}
