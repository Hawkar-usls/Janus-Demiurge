"""KEY Copilot accounting/admission preflight. No network or spending authority.
Account usage is not a per-run receipt. Missing evidence stays UNKNOWN.
"""
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tools.key_resource_immunity import request_plan
from tools.beacon_external_receiver import check,seal
from tools.key_smartkeyring import SmartKeyring,Hold

def number(value):
    if type(value) not in (int,float,str): raise Hold("CREDIT_NUMBER")
    try: d=Decimal(str(value))
    except InvalidOperation: raise Hold("CREDIT_NUMBER") from None
    if not d.is_finite() or d<0: raise Hold("CREDIT_NUMBER")
    return d

def parse_usage(report,year,month):
    """Read official user-level report; do not infer entitlement or session attribution."""
    if not isinstance(report,dict) or report.get("user")!="Hawkar-usls":raise Hold("BILLING_ACCOUNT")
    if report.get("timePeriod")!={"year":year,"month":month}:raise Hold("BILLING_PERIOD")
    rows=report.get("usageItems")
    if not isinstance(rows,list) or not rows:raise Hold("BILLING_ROWS_UNKNOWN")
    gross=net=Decimal(0)
    for r in rows:
        if not isinstance(r,dict) or r.get("product")!="Copilot" or r.get("sku")!="Copilot AI Credits" or r.get("unitType") not in ("ai-credits","credits"):raise Hold("BILLING_UNIT")
        g,n=number(r.get("grossQuantity")),number(r.get("netAmount"))
        gross+=g;net+=n
    return {"account":"Hawkar-usls","period":{"year":year,"month":month},
            "account_gross_credits":str(gross),"account_net_usd":str(net),
            "per_run_credits":None,"attribution":"ACCOUNT_TOTAL_ONLY",
            "remaining_included_credits":None,"overage_block_verified":False}

def reconcile_usage(before,after):
    unknown={"actual_session_credits":None,"account_delta_credits":None,
             "account_delta_net_usd":None,"status":"UNKNOWN_BILLING",
             "overage_block_verified":False}
    if not isinstance(before,dict) or not isinstance(after,dict):return unknown
    for r in (before,after):
        if r.get("account")!="Hawkar-usls" or r.get("attribution")!="ACCOUNT_TOTAL_ONLY":
            raise Hold("BILLING_SNAPSHOT_SCOPE")
        period=r.get("period")
        if (not isinstance(period,dict) or type(period.get("year")) is not int
                or type(period.get("month")) is not int or not 1<=period["month"]<=12):
            raise Hold("BILLING_SNAPSHOT_PERIOD")
    if before["period"]!=after["period"]:
        raise Hold("BILLING_ROLLBACK_OR_PERIOD_CHANGE")
    try:
        b,a=number(before["account_gross_credits"]),number(after["account_gross_credits"])
        bn,an=number(before["account_net_usd"]),number(after["account_net_usd"])
    except KeyError:
        raise Hold("BILLING_SNAPSHOT_FIELDS") from None
    if a<b or an<bn:raise Hold("BILLING_ROLLBACK_OR_PERIOD_CHANGE")
    return {"actual_session_credits":None,"account_delta_credits":str(a-b),
            "account_delta_net_usd":str(an-bn),
            "status":"HOLD_ACCOUNT_PAID_USAGE_OBSERVED" if an>0 else "ACCOUNT_DELTA_NOT_SESSION_ATTRIBUTION",
            "overage_block_verified":False}


def prepare():
    p=request_plan("module:RUBICON","code","rubicon-r12a-replay-advice")
    q=request_plan("module:ROWAN","code","rubicon-r12a-copilot-reservation")
    for v in (p,q):
        check(v)
        if not v["catalog_member"] or v["execution_authority"] or v["paid_budget"]!=0:raise Hold("KEY_PLAN")
    if not any(r["provider"]=="github_copilot" and r["status"]=="HOLD_COPILOT_BILLING_ROWAN" for r in p["routes"]):raise Hold("KEY_ROUTE")
    return seal({"schema":"janus.key.copilot.admission.r12a.v1","key_plan":p,"rowan_plan":q,
        "requested_session_soft_cap_credits":30,"max_cli_invocations":1,"no_retry":True,
        "billing_verified":False,"overage_block_verified":False,"rowan_reservation_commit":None,
        "remaining_included_credits":None,
        "missing_evidence":["CURRENT_INCLUDED_QUOTA","HARD_ZERO_OVERAGE_POLICY","DURABLE_ROWAN_RESERVATION"],
        "actual_session_credits":None,"account_delta_credits":None,"provider_calls":0,
        "paid_budget":0,"status":"HOLD_BILLING_AND_ROWAN","execution_authority":False,
        "production_authority":False,"gs_delta":0})

def main():
    r=prepare()
    Path("copilot-r12a-admission.json").write_text(json.dumps(r,sort_keys=True)+"\n")
    print(json.dumps(r,sort_keys=True))
if __name__=="__main__":main()
