"""R2.7 opt-in bounded capability; no model weights, no network, no policy mutation."""
import json
from janus_model.algorithmic.metacognition import team_fast,eye_fast,METHODS,feature
from janus_model.algorithmic.runtime import digest
from janus_model.algorithmic.orchestration import run as prior_run
def direct(kind,r):
    if kind=="team":return team_fast(r)
    if kind=="eye":return eye_fast(r)
    raise ValueError("family")
def adaptive(kind,r,policy):
    name=policy.get(feature(kind,r),"fast")
    return METHODS[kind][name](r)
def canonical_eye(m):
    # The underlying EYE parser strips identifiers; reject ambiguous aliases.
    from janus_model.algorithmic.nervous import validate_model
    validate_model(m)
    names=m["cause_classes"]+m["already_acquired"]
    for t in m["tests"]:names += [t["id"]]+t["depends_on"]+t["failure_domains"]+[s for pair in t["distinguishes"] for s in pair]
    if any(s!=s.strip() or not s.strip() for s in names):raise ValueError("noncanonical identifier")
def run(req,loaded=None):
    if not isinstance(req,dict) or len(json.dumps(req,allow_nan=False).encode())>32000:raise ValueError("request bound")
    k=req.get("kind")
    if k not in ("team_feasibility_r27","witness_feasibility_r27"):return prior_run(req,loaded)
    if k=="team_feasibility_r27":
        if set(req)!={"kind","required","agents","budget"}:raise ValueError("shape")
        r={x:v for x,v in req.items() if x!="kind"};family="team"
    else:
        if set(req)!={"kind","model"}:raise ValueError("shape")
        r=req["model"];canonical_eye(r);family="eye"
    ok=direct(family,r)
    out={"schema":"janus.algorithmic.r27.execution.v1","request_sha256":digest(req),"result":{"feasible":ok,"scope":"DECLARED_MODEL_FEASIBILITY_ONLY"},"method":"R26_FAST_DIRECT","neural_calls":0,"provider_calls":0,"home":False,"authority":"BOUNDED_RESEARCH_EXECUTION"}
    out["receipt_sha256"]=digest(out);return out
