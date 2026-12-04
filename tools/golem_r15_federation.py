"""GOLEM R15 capability federation. Discovery is not execution authority.
Public read-only metering is bounded and pinned to provider-owned hosts.
No third-party model calls, paid operations, or secret transfer across repos.
"""
import json, os, urllib.request, urllib.error
from pathlib import Path
from tools.scavenger_r21_atlas import choose

MANIFEST=Path(__file__).resolve().parents[1]/"protocol/GOLEM_RESOURCE_FEDERATION_R15.json"
METER={
    "tavily":("JANUS_GOLEM_TAVILY_TOKEN","https://api.tavily.com/usage"),
    "firecrawl":("JANUS_GOLEM_FIRECRAWL_TOKEN","https://api.firecrawl.dev/v2/team/credit-usage"),
}
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

def manifest():
    d=json.loads(MANIFEST.read_text())
    ids=[p["id"] for p in d["providers"]]
    if len(set(ids))!=len(ids) or set(ids)&set(d["excluded"]):raise ValueError("provider collision")
    if any(p["execution"]!="HOLD" for p in d["providers"]):raise ValueError("unexpected execution admission")
    return d

def capability_plan(task,repository,env):
    """Find candidate providers and missing local prerequisites, never expose values."""
    d=manifest()
    candidates=[]
    for p in d["providers"]:
        if task not in p["capabilities"]:continue
        local=p["repo"]==repository
        present=local and all(bool(env.get(s)) for s in p["secrets"])
        candidates.append({"provider":p["id"],"kind":p["kind"],"repo":p["repo"],
            "credential_presence":"PRESENT" if present else "MISSING" if local else "REMOTE_REPO",
            "historical_evidence":p["evidence"],"blocker":p["blocker"],"execution":"HOLD"})
    return {"task":task,"candidates":candidates,"execution_authority":False}

def route_shadow(task,repository,env,routes,ledger,now,*,baseline_pass,public_input):
    # Reuse SCAVENGER quota topology, never bypass enrollment or type boundaries.
    declared={p["id"]:p for p in manifest()["providers"]}
    eligible=[]
    for r in routes:
        p=declared.get(r.get("provider"))
        if p and p["kind"]=="inference" and task in p["capabilities"] and p["repo"]==repository and all(env.get(s) for s in p["secrets"]):
            eligible.append(r)
    plan=choose(eligible,ledger,now,baseline_pass=baseline_pass,public_input=public_input)
    return {**plan,"execution_authority":False}

def nonnegative(v):
    return v if type(v) is int and v>=0 else None

def meter_receipt(provider,d):
    if provider=="tavily":
        d=d.get("account",d)
        used=nonnegative(d.get("plan_usage"));limit=nonnegative(d.get("plan_limit"));paygo=nonnegative(d.get("paygo_usage"))
        if None in (used,limit,paygo) or used>limit:raise ValueError("invalid Tavily usage schema")
        return {"plan_used":used,"plan_limit":limit,"remaining":limit-used,"paygo_used":paygo}
    if provider=="firecrawl":
        d=d.get("data",d)
        remaining=nonnegative(d.get("remainingCredits"));plan=nonnegative(d.get("planCredits"))
        if None in (remaining,plan):raise ValueError("invalid Firecrawl usage schema")
        return {"remaining":remaining,"plan_credits":plan}
    raise ValueError("not allowlisted")

def read_meter(provider,env):
    secret,url=METER[provider]
    if not env.get(secret):return {"provider":provider,"status":"MISSING"}
    req=urllib.request.Request(url,headers={"Authorization":"Bearer "+env[secret],"Accept":"application/json"})
    try:
        with urllib.request.build_opener(NoRedirect()).open(req,timeout=20) as response:
            raw=response.read(65537)
            if len(raw)>65536:raise ValueError("oversize")
            result=meter_receipt(provider,json.loads(raw))
        return {"provider":provider,"status":"READ_ONLY_PASS",**result,"execution_authority":False}
    except urllib.error.HTTPError as e:return {"provider":provider,"status":"HTTP_HOLD","http":e.code}
    except Exception as e:return {"provider":provider,"status":"HOLD","error_type":type(e).__name__}

if __name__=="__main__":
    from datetime import datetime,timezone
    result=[read_meter(p,os.environ) for p in METER]
    print("GOLEM_R15 "+json.dumps({"observed_at":datetime.now(timezone.utc).isoformat(),"meters":result,"model_calls":0,"search_calls":0,"paid_operations":0}),flush=True)
    if any(r["status"]!="READ_ONLY_PASS" for r in result):raise SystemExit(1)
