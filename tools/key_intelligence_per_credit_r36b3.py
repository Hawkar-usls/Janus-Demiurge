"""KEY R3.6B.3: measurement of retained transfer, not dispatch or promotion.
Synthetic controls are tests of arithmetic only; production evidence must be verified
by separate custodians. No provider or model credential access.
"""
import math

def paired_gain(rows):
    """Matched held-out item-level measurements of parent, local control, teacher candidate."""
    if not rows or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("empty or repeated exam items")
    for r in rows:
        if r["kind"] not in ("transfer","retention") or any(type(r[k]) is not bool for k in ("parent","local","teacher")):
            raise ValueError("invalid paired result")
    fresh=[r for r in rows if r["kind"]=="transfer"]
    old=[r for r in rows if r["kind"]=="retention"]
    if not fresh or not old: raise ValueError("missing retention or transfer")
    gain=sum(int(r["teacher"])-int(r["local"]) for r in fresh)
    parent_gain=sum(int(r["teacher"])-int(r["parent"]) for r in fresh)
    lost=sum(r["parent"] and not r["teacher"] for r in old)
    local_lost=sum(r["local"] and not r["teacher"] for r in old)
    return {"transfer_count":len(fresh),"retention_count":len(old),
            "incremental_gain_count":gain,"parent_gain_count":parent_gain,
            "incremental_gain_rate":gain/len(fresh),
            "protected_lost":lost,"local_control_lost":local_lost}

def assess(rows=None,credits=None):
    """Never attest evidence or release a route based on this calculation alone."""
    if credits is not None and (type(credits) not in (float,int) or not math.isfinite(credits) or credits<0):
        raise ValueError("invalid credits")
    result={"status":"HOLD","execution_authority":False,"production_authority":False,
            "verified_intelligence_per_credit":None,"research_ratio":None,"measurements":None}
    if rows is None:
        return dict(result,reason="NO_MATCHED_WEIGHT_EXAM")
    m=paired_gain(rows);result["measurements"]=m
    if m["protected_lost"] or m["local_control_lost"]:
        return dict(result,reason="RETENTION_VETO")
    if m["incremental_gain_count"]<=0 or m["parent_gain_count"]<=0:
        return dict(result,reason="NO_POSITIVE_INCREMENTAL_GAIN")
    if credits is None or credits==0:
        return dict(result,reason="UNVERIFIED_OR_ZERO_CREDIT_DENOMINATOR")
    return dict(result,reason="INDEPENDENT_CAUSAL_AND_BILLING_ATTESTATION_REQUIRED",
                research_ratio=m["incremental_gain_rate"]/credits)
