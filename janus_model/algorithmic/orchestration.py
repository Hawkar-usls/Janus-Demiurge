"""R2.5 typed orchestration. Feasibility is not a minimum-cost plan."""
import json
from janus_model.algorithmic.nervous import run as prior_run,load as prior_load,validate_model,plan
from janus_model.algorithmic.runtime import digest
from janus_model.algorithmic.skill_coverage import inputs,exact,greedy
from janus_model.algorithmic import eye_solver as eye
def team(r):
    target,rows=inputs(r["required"],r["agents"],r["budget"])
    union=0
    for _,c,m in rows:
        if c<=r["budget"]:union|=m
    if union!=target:return False,"AFFORDABLE_UNION_INCOMPLETE"
    q=greedy(**r)
    if q["status"]=="COVERED":return True,"FEASIBLE_GREEDY_WITNESS"
    return exact(**r)["status"]=="COVERED","EXACT_FALLBACK"
def witness(m):
    validate_model(m);causes,tests,r,ac=eye.parse(m);pairs=eye.rivals(causes)
    # All available dependency-closed tests form the maximal feasible set.
    # Identifiability is monotone under adding witnesses in this declared model.
    maximal=set(ac)
    for k in sorted(tests):
        c=eye.closure([k],tests,ac)
        if c is not None:maximal.update(c)
    ok=eye.evaluate(frozenset(maximal),pairs,tests,r)["identifiable"]
    return ok,"MAXIMAL_DEPENDENCY_CLOSURE_CERTIFICATE"
def run(req,loaded=None):
    if not isinstance(req,dict) or len(json.dumps(req,allow_nan=False).encode())>32000:raise ValueError("bound")
    k=req.get("kind")
    if k not in ("team_feasibility","witness_feasibility"):return prior_run(req,loaded)
    if k=="team_feasibility":
        if set(req)!={"kind","required","agents","budget"}:raise ValueError("shape")
        r={x:v for x,v in req.items() if x!="kind"};ok,method=team(r)
    else:
        if set(req)!={"kind","model"}:raise ValueError("shape")
        ok,method=witness(req["model"])
    out={"schema":"janus.algorithmic.r25.execution.v1","request_sha256":digest(req),"result":{"feasible":ok,"scope":"DECLARED_MODEL_FEASIBILITY_ONLY"},"method":method,"neural_calls":0,"provider_calls":0,"home":False,"authority":"BOUNDED_RESEARCH_EXECUTION"}
    out["receipt_sha256"]=digest(out);return out
