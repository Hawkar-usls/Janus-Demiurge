"""STEAM OBSERVATORY R1. Aggregate public data only; no account access.
Hardware shares describe respondents, not available resources or consent.
"""
import datetime as dt
from decimal import Decimal
import json, math, urllib.request, urllib.parse, urllib.error

APPIDS=(730,570,440)
PLAYER_URL="https://api.steampowered.com/ISteamUserStats/GetNumberOfCurrentPlayers/v1/"
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

def coverage_bounds(bins,minimum_gb):
    """Marginal capacity bounds from an incomplete, disjoint GB histogram."""
    if type(minimum_gb) is not int or minimum_gb<1:raise ValueError("threshold")
    known=Decimal(0); eligible=Decimal(0); seen=set()
    for name,value in bins.items():
        if not isinstance(name,str) or not name.isdigit() or int(name)<1 or int(name) in seen:raise ValueError("bin")
        seen.add(int(name))
        if isinstance(value,bool):raise ValueError("share")
        d=Decimal(str(value))
        if not d.is_finite() or not 0<=d<=100:raise ValueError("share")
        known+=d
        if int(name)>=minimum_gb:eligible+=d
    if known>100:raise ValueError("overfull histogram")
    return {"lower_pct":str(eligible),"upper_pct":str(eligible+100-known),"unknown_pct":str(100-known),"kind":"capacity_only_not_compatibility"}

def weight_gib(parameters,bits):
    if type(parameters) is not int or parameters<1 or bits not in (4,8,16):raise ValueError("model")
    return parameters*bits/8/2**30

def collect():
    """Exactly three unauthenticated public GETs, stop on any failure, no retries."""
    opener=urllib.request.build_opener(NoRedirect())
    rows=[]
    for app in APPIDS:
        url=PLAYER_URL+"?"+urllib.parse.urlencode({"appid":app})
        req=urllib.request.Request(url,headers={"Accept":"application/json","User-Agent":"JANUS-Observatory/1.0"})
        with opener.open(req,timeout=15) as r:
            raw=r.read(65537)
            if len(raw)>65536:raise ValueError("oversize")
            d=json.loads(raw)["response"]
        if d.get("result")!=1 or type(d.get("player_count")) is not int or d["player_count"]<0:raise ValueError("invalid observation")
        rows.append({"appid":app,"observed_at":dt.datetime.now(dt.timezone.utc).isoformat(),"players":d["player_count"]})
    return rows

def prequential(rows):
    """One-step persistence versus trailing-three mean on equally spaced data.
    First three observations are warm-up, never train or score on future labels."""
    if len(rows)<8:return {"status":"HOLD_INSUFFICIENT_HISTORY","n":len(rows)}
    times=[]; values=[]
    for r in rows:
        t=dt.datetime.fromisoformat(r["observed_at"])
        if t.tzinfo is None or type(r["players"]) is not int or r["players"]<0:raise ValueError("invalid observation")
        times.append(t);values.append(r["players"])
    if len({r["appid"] for r in rows})!=1:raise ValueError("mixed apps")
    gaps=[(b-a).total_seconds() for a,b in zip(times,times[1:])]
    if min(gaps)<=0 or max(gaps)>min(gaps)*1.1:return {"status":"HOLD_IRREGULAR_CADENCE"}
    p=[];m=[]
    for i in range(3,len(values)):
        p.append(abs(values[i]-values[i-1]))
        m.append(abs(values[i]-sum(values[i-3:i])/3))
    return {"status":"DESCRIPTIVE_EXAM","n":len(p),"persistence_mae":sum(p)/len(p),"mean3_mae":sum(m)/len(m),"production_admission":False}

if __name__=="__main__":
    try:
        print("STEAM_OBS "+json.dumps({"status":"PUBLIC_SAMPLE_PASS","rows":collect(),"account_queries":0,"credential_used":False}),flush=True)
    except Exception as e:
        print("STEAM_OBS "+json.dumps({"status":"HOLD","error_type":type(e).__name__}),flush=True)
        raise SystemExit(1)
