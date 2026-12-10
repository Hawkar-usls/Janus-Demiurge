"""KEY Copilot accounting/admission preflight. No network or spending authority.
Account usage is not a per-run receipt. Missing evidence stays UNKNOWN.
"""
import json
import os
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.request import Request, build_opener, HTTPRedirectHandler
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
    # Documented AI-credit API aliases plus separately metered Cloud Agent.
    # Do not add credit pools or infer allowance from these accounting rows.
    aliases={("Copilot","Copilot AI Credits"):"AI_CREDITS",
             ("Copilot AI Credits","AI Credit"):"AI_CREDITS",
             ("Copilot","Copilot Cloud Agent"):"CLOUD_AGENT"}
    totals={}
    for r in rows:
        if not isinstance(r,dict) or not isinstance(r.get("product"),str) or not isinstance(r.get("sku"),str):
            raise Hold("BILLING_UNIT")
        sku=aliases.get((r["product"],r["sku"]))
        if sku is None or r.get("unitType") not in ("ai-credits","credits"):
            raise Hold("BILLING_UNIT")
        g,n=number(r.get("grossQuantity")),number(r.get("netAmount"))
        old=totals.get(sku,(Decimal(0),Decimal(0)))
        totals[sku]=(old[0]+g,old[1]+n)
    # Preserve legacy fields only for a homogeneous AI-credit report.
    gross=totals["AI_CREDITS"][0] if set(totals)=={"AI_CREDITS"} else None
    net=sum((v[1] for v in totals.values()),Decimal(0))
    return {"account":"Hawkar-usls","period":{"year":year,"month":month},
            "account_gross_credits":str(gross) if gross is not None else None,"account_net_usd":str(net),
            "sku_usage":{k:{"gross_credits":str(v[0]),"net_usd":str(v[1])} for k,v in sorted(totals.items())},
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
    # A changed SKU set is unknown coverage, not zero usage.
    bs,as_=before.get("sku_usage"),after.get("sku_usage")
    if not isinstance(bs,dict) or not isinstance(as_,dict) or set(bs)!=set(as_) or not bs:
        return unknown
    if set(bs)-{"AI_CREDITS","CLOUD_AGENT"}:
        raise Hold("BILLING_UNIT")
    deltas={}
    try:
        for k in bs:
            g0,g1=number(bs[k]["gross_credits"]),number(as_[k]["gross_credits"])
            n0,n1=number(bs[k]["net_usd"]),number(as_[k]["net_usd"])
            if g1<g0 or n1<n0:raise Hold("BILLING_ROLLBACK_OR_PERIOD_CHANGE")
            deltas[k]={"delta_credits":str(g1-g0),"delta_net_usd":str(n1-n0)}
        bn,an=number(before["account_net_usd"]),number(after["account_net_usd"])
        if bn!=sum((number(v["net_usd"]) for v in bs.values()),Decimal(0)) or an!=sum((number(v["net_usd"]) for v in as_.values()),Decimal(0)):
            raise Hold("BILLING_SNAPSHOT_TOTAL")
    except (KeyError,TypeError):
        raise Hold("BILLING_SNAPSHOT_FIELDS") from None
    if set(bs)!={"AI_CREDITS"}:
        return {"actual_session_credits":None,"account_delta_credits":None,
                "account_delta_net_usd":str(an-bn),"sku_deltas":deltas,
                "status":"HOLD_ACCOUNT_PAID_USAGE_OBSERVED" if an>0 else "SKU_DELTAS_NOT_SESSION_ATTRIBUTION",
                "overage_block_verified":False}
    try:
        b,a=number(before["account_gross_credits"]),number(after["account_gross_credits"])
        if b!=number(bs["AI_CREDITS"]["gross_credits"]) or a!=number(as_["AI_CREDITS"]["gross_credits"]):
            raise Hold("BILLING_SNAPSHOT_TOTAL")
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

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _read_current_usage(token, year, month):
    """Fixed personal account GET. Never retain HTTP bodies or credentials."""
    if not isinstance(token, str) or not token or len(token)>4096 or "\r" in token or "\n" in token:
        raise Hold("BILLING_READ_CREDENTIAL_UNAVAILABLE")
    if type(year) is not int or type(month) is not int or not 2026<=year<=2100 or not 1<=month<=12:
        raise Hold("BILLING_PERIOD")
    url=("https://api.github.com/users/Hawkar-usls/settings/billing/ai_credit/usage"
         +"?year="+str(year)+"&month="+str(month))
    req=Request(url,method="GET",headers={"Accept":"application/vnd.github+json",
        "Authorization":"Bearer "+token,"X-GitHub-Api-Version":"2026-03-10"})
    try:
        with build_opener(_NoRedirect()).open(req,timeout=20) as response:
            if response.getcode()!=200:raise Hold("BILLING_HTTP_UNKNOWN")
            if response.headers.get("Link"):raise Hold("BILLING_PAGINATION_UNSUPPORTED")
            raw=response.read(2_000_001)
            if len(raw)>2_000_000:raise Hold("BILLING_RESPONSE_BOUND")
            return json.loads(raw)
    except HTTPError as exc:
        raise Hold("BILLING_HTTP_"+str(exc.code)) from None
    except (OSError,ValueError,TypeError):
        raise Hold("BILLING_TRANSPORT_OR_SCHEMA") from None


def observe_current_usage(*, env=None, read=_read_current_usage, now=None):
    """Read-only observation; metered history is not a remaining allowance or hard budget."""
    env=os.environ if env is None else env
    now=datetime.now(timezone.utc) if now is None else now
    result={"schema":"janus.key.copilot.usage_observation.r13.v1",
        "run_id":env.get("GITHUB_RUN_ID"),"period":{"year":now.year,"month":now.month},
        "usage_observed":False,"paid_usage_observed":None,"remaining_included_credits":None,
        "hard_zero_overage_verified":False,"reservation_commit":None,"provider_calls":0,
        "execution_authority":False,"status":"HOLD","reason":"RUNTIME_SCOPE"}
    if (env.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge"
            or env.get("GITHUB_REF")!="refs/heads/main"
            or env.get("GITHUB_RUN_ATTEMPT")!="1"
            or not isinstance(result["run_id"],str) or not result["run_id"].isdigit()):
        return seal(result)
    token=env.get("KEY_BILLING_READ_TOKEN","")
    if not token:
        result["reason"]="BILLING_READ_CREDENTIAL_UNAVAILABLE"
        return seal(result)
    try:
        report=read(token,now.year,now.month)
        parsed=parse_usage(report,now.year,now.month)
        result.update(usage_observed=True,
            paid_usage_observed=number(parsed["account_net_usd"])>0,
            reason="ACCOUNT_USAGE_ONLY_NOT_ALLOWANCE_OR_HARD_BUDGET")
        if result["paid_usage_observed"]:
            result["reason"]="HOLD_ACCOUNT_PAID_USAGE_OBSERVED"
    except Hold as exc:
        # Only known bounded diagnostic categories can leave the runner.
        msg=str(exc)
        allowed={"BILLING_READ_CREDENTIAL_UNAVAILABLE","BILLING_PERIOD","BILLING_HTTP_UNKNOWN",
                 "BILLING_PAGINATION_UNSUPPORTED","BILLING_RESPONSE_BOUND","BILLING_TRANSPORT_OR_SCHEMA",
                 "BILLING_ACCOUNT","BILLING_ROWS_UNKNOWN","BILLING_UNIT","CREDIT_NUMBER"}
        result["reason"]=msg if msg in allowed or msg in {"BILLING_HTTP_"+str(x) for x in (400,401,403,404,429,500,503)} else "BILLING_OBSERVATION_UNKNOWN"
    except (ValueError,TypeError,KeyError,OSError):
        result["reason"]="BILLING_OBSERVATION_UNKNOWN"
    return seal(result)


def main():
    r=seal({**check(prepare()),"billing_observation":observe_current_usage()})
    Path("copilot-r12a-admission.json").write_text(json.dumps(r,sort_keys=True)+"\n")
    print(json.dumps(r,sort_keys=True))
if __name__=="__main__":main()
