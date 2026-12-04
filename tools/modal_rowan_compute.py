"""Modal compute estimates and read-only metering. Never launches workloads.
Published rates are estimates, not an account-specific quote or hard bound.
"""
from decimal import Decimal, InvalidOperation
import json, re

GPU_USD_SECOND={k:Decimal(v) for k,v in {
"B300":"0.002497","B200":"0.002081","H200":"0.001386","H100":"0.001192",
"RTX_PRO_6000":"0.000942","A100_80GB":"0.000747","A100_40GB":"0.000608",
"L40S":"0.000553","A10":"0.000275","L4":"0.000206","T4":"0.000150"}.items()}
CPU=Decimal("0.0000131")
MEM=Decimal("0.00000222")
PRICE_SOURCE="https://modal.com/pricing"
PRICE_DATE="2026-12-05"

def dec(value):
    try:
        if isinstance(value,bool):raise ValueError()
        x=Decimal(str(value))
        if not x.is_finite() or x<0:raise ValueError()
        return x
    except (InvalidOperation,ValueError,TypeError):raise ValueError("invalid nonnegative amount") from None

def estimate(gpu,seconds,cores,gib):
    if gpu not in GPU_USD_SECOND or type(seconds) is not int or not 1<=seconds<=3600:raise ValueError("invalid job")
    c,m=dec(cores),dec(gib)
    if not Decimal("0.125")<=c<=64 or not Decimal("0.125")<=m<=512:raise ValueError("invalid resources")
    return (GPU_USD_SECOND[gpu]+CPU*c+MEM*m)*seconds

def plan(candidates,seconds,cores,gib,*,remaining_credit=None,spend_limit=None,verified=False):
    prices=sorted((estimate(g,seconds,cores,gib),g) for g in set(candidates))
    if not prices:raise ValueError("no compatible candidate")
    rate,g=prices[0]
    # Candidate list must be externally checked for VRAM and workload suitability.
    # Estimates omit variable ancillary charges and are not an enforceable cap.
    observed=verified is True and remaining_credit is not None and spend_limit is not None
    status="HOLD_CREDIT_OR_SPEND_LIMIT"
    if observed and dec(spend_limit)==0 and dec(remaining_credit)>=rate*2:
        status="REVIEW_PLAN_ONLY"
    return {"gpu":g,"seconds":seconds,"estimated_usd":str(rate),
            "planning_reserve_usd":str(rate*2),"status":status,
            "rate_source":PRICE_SOURCE,"rate_date":PRICE_DATE,
            "execution_authority":False,"model_api_admitted":False}

def numbers(mapping):
    """Only known-safe numeric values and resource labels; no raw account data."""
    if not isinstance(mapping,dict):return {}
    out={}
    for k,v in mapping.items():
        if not isinstance(k,str) or not re.fullmatch(r"[A-Za-z0-9_ .:/()-]{1,70}",k):continue
        if isinstance(v,(int,float,Decimal)) and not isinstance(v,bool):
            s=str(v)
            if re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?",s):out[k]=s
    return out

def read_only():
    import modal
    ws=modal.Workspace.from_context()
    # The billing SDK returns maps, not scalar USD values.
    s=ws.billing.summary()
    rates=ws.billing.rates()
    return {"status":"READ_ONLY_PASS","metered_cost":numbers(s.metered_cost),
            "billed_cost":numbers(s.billed_cost),
            "adjustments":numbers(s.adjustments),"rates":numbers(rates),
            "remaining_credit_verified":False,"spend_limit_verified":False,
            "compute_started":False}
if __name__=="__main__":
    try:print("MODAL_R21 "+json.dumps(read_only(),sort_keys=True),flush=True)
    except Exception as e:
        print("MODAL_R21 "+json.dumps({"status":"READ_ONLY_HOLD","error_type":type(e).__name__,"compute_started":False}),flush=True)
        raise SystemExit(1)
