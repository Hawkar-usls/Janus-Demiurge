"""Selective teacher intake: local-first, evidence-gated, proposal only.
The original AKINATOR resolves a bounded binary inquiry; KEY controls all
authority. A missing local proof is not a demonstrated local failure.
"""
import hashlib,json,math,re
from tools.beacon_external_receiver import seal,check

def local_arithmetic(values):
    if type(values) is not list or not 1<=len(values)<=16 or any(type(x) is not int or abs(x)>1000 for x in values):
        raise ValueError("unsupported input")
    return {"sum":sum(values),"product":math.prod(values),"count_even":sum(x%2==0 for x in values)}

def canonical_teacher(raw):
    if type(raw) is not str or len(raw)>512 or not re.fullmatch(r'(?:sum|product|count_even|json|[ \t\r\n{}":,0-9\x60+\-])*',raw):
        raise ValueError("unsafe response")
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d: raise ValueError("duplicate")
            d[k]=v
        return d
    m=re.fullmatch(r'\s*\x60{3}(?:json)?\s*(.*?)\s*\x60{3}\s*',raw,re.S)
    d=json.loads(m.group(1) if m else raw,object_pairs_hook=unique)
    if type(d) is not dict or set(d)!={"sum","product","count_even"} or any(type(v) is not int for v in d.values()):
        raise ValueError("schema")
    return d

def decide(local_state, *, billing=False, model=False, security=False, terms=False, budget=None, reserve=150, estimated_upper_cost=None, forecast_gain_lower=None):
    if local_state not in ("VERIFIED_SOLVED","VERIFIED_EXHAUSTED","UNKNOWN"):
        raise ValueError("local_state")
    base={"local_state":local_state,"execution_authority":False,"production_authority":False,"provider_calls":0}
    if local_state=="VERIFIED_SOLVED":
        return dict(base,status="LOCAL_ONLY",reason="VERIFIED_LOCAL_SOLUTION")
    if local_state=="UNKNOWN":
        return dict(base,status="HOLD",reason="LOCAL_EVIDENCE_INCOMPLETE")
    blocked=[k for k,v in {"billing":billing,"model":model,"security":security,"terms":terms}.items() if v is not True]
    def valid(n): return type(n) in (int,float) and math.isfinite(n) and n>=0
    if not all(valid(x) for x in (budget,reserve,estimated_upper_cost)):
        blocked.append("BUDGET_OR_COST_UNKNOWN")
    elif budget-reserve<estimated_upper_cost:
        blocked.append("RESERVE")
    if not valid(forecast_gain_lower) or forecast_gain_lower<=0:
        blocked.append("GAIN_NOT_ATTESTED")
    return dict(base,status="HOLD" if blocked else "TEACHER_PROPOSAL_ONLY",reason="ADMISSION_INCOMPLETE" if blocked else "BOUNDED_LOCAL_FAILURE_AND_POSITIVE_GAIN",blocked=blocked)

def inquire(Inquiry,Question,proof):
    """The caller validates source provenance and builds the typed local proof.
    Only the sealed proof of the exact status is accepted by the inquiry.
    """
    body=check(proof)
    status=body["local_state"]
    if status not in ("VERIFIED_SOLVED","VERIFIED_EXHAUSTED","UNKNOWN"): raise ValueError("proof")
    q=Inquiry(["LOCAL_SOLVED","LOCAL_EXHAUSTED"],1,"KEY",["LOCAL_VERIFIER"])
    question=Question("local_verified_solution","LOCAL_VERIFIER",frozenset({"LOCAL_SOLVED"}),1)
    pre=q.propose([question]);assert pre is not None
    answer=True if status=="VERIFIED_SOLVED" else False if status=="VERIFIED_EXHAUSTED" else None
    q.observe(answer,proof,lambda ask,a,rc: rc==proof and check(rc)==body and ask.id=="local_verified_solution" and ((a is True and status=="VERIFIED_SOLVED") or (a is False and status=="VERIFIED_EXHAUSTED")))
    return q.result()
