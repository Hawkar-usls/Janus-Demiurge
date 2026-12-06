"""R2.6 bounded feasibility optimizations and data-only metrology policy."""
import itertools,json
from janus_model.algorithmic.skill_coverage import inputs,exact
from janus_model.algorithmic.nervous import validate_model,plan
from janus_model.algorithmic.orchestration import team,witness
from janus_model.algorithmic import eye_solver as eye
from janus_model.algorithmic.runtime import digest
def team_fast(r):
    target,rows=inputs(r["required"],r["agents"],r["budget"]);budget=r["budget"]
    masks={}
    for _,cost,mask in rows:
        if cost<=budget and mask:
            if mask==target:return True
            masks[mask]=min(cost,masks.get(mask,budget+1))
    # Repeated identical masks cannot improve a positive-cost cover.
    union=0
    for mask in masks:union|=mask
    if union!=target:return False
    dp={0:0}
    for mask,c in masks.items():
        for old,v in list(dp.items()):
            new=old|mask;cost=v+c
            if cost<=budget:
                if new==target:return True
                if cost<dp.get(new,budget+1):dp[new]=cost
    return False
def eye_fast(m):
    validate_model(m);causes,tests,r,ac=eye.parse(m);maximal=set(ac)
    for k in tests:
        c=eye.closure([k],tests,ac)
        if c is not None:maximal.update(c)
    for pair in eye.rivals(causes):
        sep=[t for t in maximal if pair in tests[t]["distinguishes"]]
        if not sep:return False
        if r["required_independent_separators_per_pair"]==2 and not any(eye.independent(a,b,tests,True) for a,b in itertools.combinations(sep,2)):return False
    return True
def feature(kind,r):
    if kind=="team":return "team:"+str(len(r["required"]))+":"+str(len(r["agents"])//4)
    return "eye:"+str(len(r["cause_classes"]))+":"+str(len(r["tests"])//2)+":"+str(r["requirements"]["required_independent_separators_per_pair"])
METHODS={"team":{"exact":lambda r:exact(**r)["status"]=="COVERED","prior":lambda r:team(r)[0],"fast":team_fast},"eye":{"exact":lambda r:plan(r)["status"]=="PLAN_CANDIDATE","prior":lambda r:witness(r)[0],"fast":eye_fast}}
def route(kind,r,policy):
    key=feature(kind,r);name=policy.get(key,"exact");methods=METHODS[kind]
    if name not in methods:raise ValueError("method")
    return methods[name](r),name
