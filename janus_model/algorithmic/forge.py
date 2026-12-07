"""R2.8 bounded data-only algorithm genomes. No generated Python, eval or mutation of the core."""
import itertools
from functools import partial
from janus_model.algorithmic.skill_coverage import inputs
from janus_model.algorithmic.nervous import validate_model
from janus_model.algorithmic import eye_solver as eye
from janus_model.algorithmic.runtime import digest
SPACE={"team":{"order":["input","cost","coverage"],"dominance":[False,True],"dense":[False,True]},"eye":{"closure":["individual","fixed_point"],"index":[False,True],"domains":["sets","bits"]}}
ROOTS={"team":{"order":"input","dominance":False,"dense":False},"eye":{"closure":"individual","index":False,"domains":"sets"}}
def genome(family,config):
    if family not in SPACE or set(config)!=set(SPACE[family]) or any(type(config[k]) is not type(v[0]) or config[k] not in v for k,v in SPACE[family].items()):raise ValueError("genome")
    d={"family":family,"config":dict(config),"compiler":"R28_DATA_ONLY_V1"}
    return {**d,"id":digest(d)}
def neighbors(g):
    for k,values in SPACE[g["family"]].items():
        for v in values:
            if v!=g["config"][k]:yield genome(g["family"],g["config"]|{k:v})
def team(r,config):
    target,rows=inputs(r["required"],r["agents"],r["budget"]);budget=r["budget"];masks={}
    for _,c,m in rows:
        if c<=budget and m:
            if m==target:return True
            masks[m]=min(c,masks.get(m,budget+1))
    union=0
    for m in masks:union|=m
    if union!=target:return False
    items=list(masks.items())
    if config["dominance"]:
        items=[(m,c) for m,c in items if not any(n!=m and n|m==n and d<=c for n,d in items)]
    if config["order"]=="cost":items.sort(key=lambda z:(z[1],-z[0].bit_count(),z[0]))
    if config["order"]=="coverage":items.sort(key=lambda z:(-z[0].bit_count(),z[1],z[0]))
    if config["dense"]:
        dp=[budget+1]*(target+1);dp[0]=0
        for m,c in items:
            # OR is monotone in integer mask; descending order prevents reuse.
            for old in range(target,-1,-1):
                v=dp[old]+c;new=old|m
                if v<=budget:
                    if new==target:return True
                    if v<dp[new]:dp[new]=v
    else:
        dp={0:0}
        for m,c in items:
            for old,v in list(dp.items()):
                new=old|m;v+=c
                if v<=budget:
                    if new==target:return True
                    if v<dp.get(new,budget+1):dp[new]=v
    return False
def witness(m,config):
    validate_model(m);causes,tests,r,ac=eye.parse(m);maximal=set(ac)
    if config["closure"]=="individual":
        for k in tests:
            c=eye.closure([k],tests,ac)
            if c is not None:maximal.update(c)
    else:
        # Least fixed point of available dependency-closed observations.
        while True:
            new={k for k,t in tests.items() if t["available"] and all(d in maximal for d in t["depends_on"])}
            if new<=maximal:break
            maximal.update(new)
    pairs=eye.rivals(causes);index={}
    if config["index"]:
        for k in maximal:
            for p in tests[k]["distinguishes"]:index.setdefault(p,[]).append(k)
    bits={}
    if config["domains"]=="bits":
        labels={s for k in maximal for s in tests[k]["failure_domains"]};codes={s:1<<i for i,s in enumerate(sorted(labels))}
        bits={k:sum(codes[s] for s in tests[k]["failure_domains"]) for k in maximal}
    for p in pairs:
        sep=index.get(p,[]) if config["index"] else [k for k in maximal if p in tests[k]["distinguishes"]]
        if not sep:return False
        if r["required_independent_separators_per_pair"]==2:
            if config["domains"]=="bits":ok=any(bits[a] and bits[b] and not bits[a]&bits[b] for a,b in itertools.combinations(sep,2))
            else:ok=any(eye.independent(a,b,tests,True) for a,b in itertools.combinations(sep,2))
            if not ok:return False
    return True
def materialize(g):
    if genome(g["family"],g["config"])!=g:raise ValueError("genome digest")
    return partial(team if g["family"]=="team" else witness,config=g["config"])
def work_proxy(g,r):
    """Structural operation proxy, not a calibrated time model."""
    c=g["config"]
    if g["family"]=="team":
        k=len(r["required"]);n=len(r["agents"]);u=len({tuple(sorted(set(a["skills"]))) for a in r["agents"] if a["cost"]<=r["budget"]})
        states=2**k if c["dense"] else min(2**k,2**min(u,10))
        return n+k+u*states+(u*u if c["dominance"] else 0)+(u*max(1,u.bit_length()) if c["order"]!="input" else 0)
    n=len(r["tests"]);k=len(r["cause_classes"]);p=k*(k-1)//2;edges=sum(len(t["depends_on"]) for t in r["tests"])
    return n+edges+(n+edges)*(n if c["closure"]=="individual" else max(1,n//2))+(n*p if not c["index"] else sum(len(t["distinguishes"]) for t in r["tests"])+p)+(n*n if c["domains"]=="bits" else 0)
