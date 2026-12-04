"""STEAM OBSERVATORY R2.1: public aggregate activity, not bot attribution.
UTC hourly observations; same-hour robust baseline; no interpolation or retry.
All network hosts and app IDs are fixed. No Steam credentials are required.
"""
import base64, datetime as dt, hashlib, json, math, os, re, statistics as st, urllib.request, urllib.error
from pathlib import Path
APPS=(2767030,367520,1030300)
BASE="https://api.steampowered.com/"
REPO="Hawkar-usls/Janus-Demiurge"
REF="observatory/steam-r21-data"
DATA="observatory/steam-r21"
UTC=dt.timezone.utc
class Hold(ValueError):pass
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

def canonical(d):return json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def utc(value):
    t=dt.datetime.fromisoformat(value)
    if t.tzinfo is None:raise Hold("timezone required")
    return t.astimezone(UTC)
def slot(t):return t.astimezone(UTC).replace(minute=0,second=0,microsecond=0)
def get_json(url,token=None,body=None,method=None):
    headers={"Accept":"application/json","User-Agent":"JANUS-Steam-Observatory/2.1"}
    if token:headers.update(Authorization="Bearer "+token)
    if body is not None:headers["Content-Type"]="application/json"
    req=urllib.request.Request(url,headers=headers,data=None if body is None else canonical(body),method=method)
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=15) as r:
        raw=r.read(1000001)
    if len(raw)>1000000:raise Hold("oversized response")
    return json.loads(raw)
def observe(app,kind,fetch=get_json):
    if app not in APPS:raise Hold("unknown game")
    if kind=="ccu":
        url=BASE+"ISteamUserStats/GetNumberOfCurrentPlayers/v1/?appid="+str(app)
        d=fetch(url)["response"]
        if d.get("result")!=1 or type(d.get("player_count")) is not int or d["player_count"]<0:raise Hold("invalid CCU")
        return d["player_count"]
    if kind=="achievements":
        d=fetch(BASE+"ISteamUserStats/GetGlobalAchievementPercentagesForApp/v2/?gameid="+str(app))["achievementpercentages"]["achievements"]
        if not isinstance(d,list) or len(d)>3000:raise Hold("invalid achievement list")
        out={}
        for x in d:
            n=x["name"];p=x["percent"]
            # Valve can serialize a percentage as a decimal string.
            if isinstance(p,str) and re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{1,40})?",p):
                p=float(p)
            if not isinstance(n,str) or not 1<=len(n)<=200 or n in out or type(p) not in (int,float) or not math.isfinite(p) or not 0<=p<=100:raise Hold("invalid achievement")
            out[n]=p
        return out
    if kind=="news":
        d=fetch(BASE+"ISteamNews/GetNewsForApp/v2/?appid="+str(app)+"&count=10&maxlength=1")["appnews"]["newsitems"]
        if not isinstance(d,list) or len(d)>10:raise Hold("invalid news")
        out=[]
        for x in d:
            if type(x.get("date")) is not int or not 0<=x["date"]<=4102444800:raise Hold("invalid date")
            if not isinstance(x.get("gid"),str) or not isinstance(x.get("title"),str):raise Hold("invalid news")
            out.append({"id":x["gid"][:100],"published_at":dt.datetime.fromtimestamp(x["date"],UTC).isoformat(),"title":x["title"][:300]})
        return out
    raise Hold("unknown observation")
def collect(now,context=False,fetch=get_json):
    s=slot(now);rows=[]
    for app in APPS:
        r={"appid":app}
        for kind in ("ccu","news","achievements") if context else ("ccu",):
            t=dt.datetime.now(UTC)
            try:r[kind]={"status":"PASS","value":observe(app,kind,fetch),"observed_at":t.isoformat()}
            except (OSError,ValueError,KeyError,TypeError,AttributeError) as e:
                r[kind]={"status":"HOLD","error_type":type(e).__name__,"reason":str(e) if isinstance(e,Hold) else "request_or_schema_failure","observed_at":t.isoformat()}
        rows.append(r)
    return {"schema":"steam.observatory.r21.hour.v1","slot":s.isoformat(),"context_sample":context,"rows":rows,"credential_used":False,"account_queries":0}
def values(samples):
    """Require unique actual hours, never infer missing observations."""
    result={a:{} for a in APPS};seen=set()
    for s in samples:
        t=utc(s["slot"])
        if t!=slot(t) or t in seen or s.get("schema")!="steam.observatory.r21.hour.v1":raise Hold("duplicate or invalid slot")
        seen.add(t)
        ids=set()
        for r in s["rows"]:
            a=r["appid"]
            if a not in result or a in ids:raise Hold("invalid app")
            ids.add(a);c=r.get("ccu",{})
            if c.get("status")!="PASS":continue
            v=c["value"];obs=utc(c["observed_at"])
            if type(v) is not int or v<0:raise Hold("invalid count")
            # Late responses spanning the UTC boundary are not assigned a false hour.
            if slot(obs)==t:result[a][t]=v
    return result
def anomaly(series,t):
    """Previous 7+ same-hour observations within 28 days; log-MAD with floor.
    Threshold is exploratory, not a calibrated probability of misconduct.
    """
    past=[math.log1p(v) for k,v in series.items() if k<t and k.hour==t.hour and t-k<=dt.timedelta(days=28)]
    if t not in series or len(past)<7:return {"status":"INSUFFICIENT_HISTORY","matched_hours":len(past)}
    center=st.median(past);mad=st.median(abs(x-center) for x in past)
    scale=max(1.4826*mad,0.05);z=(math.log1p(series[t])-center)/scale
    return {"status":"CANDIDATE" if abs(z)>=5 else "WITHIN_SCREEN","matched_hours":len(past),"robust_z":round(z,4),"expected_median":round(math.expm1(center),1),"observed":series[t],"direction":"UP" if z>0 else "DOWN","attribution":"UNDETERMINED"}
def daily_periodicity(series):
    pairs=[(math.log1p(series[t-dt.timedelta(hours=24)]),math.log1p(v)) for t,v in sorted(series.items()) if t-dt.timedelta(hours=24) in series]
    if len(pairs)<48:return {"status":"INSUFFICIENT_HISTORY","pairs":len(pairs)}
    a,b=zip(*pairs)
    if st.pstdev(a)==0 or st.pstdev(b)==0:return {"status":"CONSTANT_OR_DEGENERATE","pairs":len(pairs)}
    return {"status":"DESCRIPTIVE","lag24_correlation":round(st.correlation(a,b),4),"pairs":len(pairs)}
def achievement_changes(samples,app):
    snapshots=[]
    for s in sorted(samples,key=lambda x:utc(x["slot"])):
        for r in s["rows"]:
            a=r.get("achievements",{})
            if r["appid"]==app and a.get("status")=="PASS":
                snapshots.append((a["observed_at"],a["value"]))
    if len(snapshots)<2:return {"status":"INSUFFICIENT_HISTORY","snapshots":len(snapshots)}
    (ta,a),(tb,b)=snapshots[-2:]
    common=set(a)&set(b)
    if not common:return {"status":"NO_COMMON_ACHIEVEMENTS"}
    deltas=[(name,round(b[name]-a[name],5)) for name in common]
    deltas.sort(key=lambda v:(-abs(v[1]),v[0]))
    return {"status":"DESCRIPTIVE_ONLY","from":ta,"to":tb,"matched":len(common),"added":len(set(b)-set(a)),"removed":len(set(a)-set(b)),"largest_changes_pp":deltas[:5],"attribution":"UNKNOWN_DENOMINATOR_AND_COMPLETION_EFFECTS"}

def analyze(samples):
    allv=values(samples); latest=max((utc(s["slot"]) for s in samples),default=None)
    if latest is None:return {"status":"NO_DATA"}
    out={str(a):{"sample_count":len(v),"latest":anomaly(v,latest),"daily":daily_periodicity(v),"achievements":achievement_changes(samples,a)} for a,v in allv.items()}
    candidates=[a for a,r in out.items() if r["latest"]["status"]=="CANDIDATE"]
    same_direction=len(candidates)>1 and len({out[a]["latest"]["direction"] for a in candidates})==1
    news={}
    for a in APPS:
        found={}
        for s in samples:
            for row in s["rows"]:
                if row["appid"]!=a or row.get("news",{}).get("status")!="PASS":continue
                for n in row["news"]["value"]:
                    if abs((utc(n["published_at"])-latest).total_seconds())<=48*3600:found[n["id"]]=n
        news[str(a)]=list(found.values())[:20]
    return {"slot":latest.isoformat(),"games":out,"same_hour_same_direction":same_direction,"candidate_apps":candidates,"nearby_news_48h":news,"verdict":"NO_BOT_ATTRIBUTION_FROM_AGGREGATES","notes":"News proximity is not a causal explanation. Achievement snapshots are descriptive and have unknown denominator changes."}
def load_history(root,now):
    rows=[]
    cutoff=slot(now)-dt.timedelta(days=28)
    for f in sorted(root.glob("*/*.json")):
        if f.is_symlink() or f.stat().st_size>1000000:raise Hold("unsafe history")
        s=json.loads(f.read_text())
        if cutoff<=utc(s["slot"])<=slot(now):rows.append(s)
    return rows
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO:raise Hold("repository gate")
    token=os.environ.get("GITHUB_TOKEN")
    if not token:raise Hold("missing storage token")
    now=dt.datetime.now(UTC);s=slot(now)
    path=DATA+"/"+s.strftime("%Y-%m")+"/"+s.strftime("%Y-%m-%dT%H")+".json"
    url="https://api.github.com/repos/"+REPO+"/contents/"+path
    # Do not spend public API calls when this hour is already stored.
    try:
        get_json(url+"?ref=observatory%2Fsteam-r21-data",token)
    except urllib.error.HTTPError as e:
        if e.code!=404:raise
    else:
        print("STEAM_R21 "+json.dumps({"status":"ALREADY_OBSERVED","slot":s.isoformat()}));return
    root=Path(os.environ["STEAM_DATA_ROOT"])
    history=load_history(root,now)
    context=not any(x.get("context_sample") and utc(x["slot"]).date()==s.date() for x in history)
    sample=collect(now,context)
    # Create-only storage, no overwrite/retry on conflicts.
    raw=canonical(sample)
    r=get_json(url,token,{"message":"Steam Observatory hourly aggregate sample","branch":REF,"content":base64.b64encode(raw).decode()},method="PUT")
    commit=r["commit"]["sha"]
    report=analyze([*history,sample])
    from tools.steam_observatory_r22 import report as fingerprint
    fingerprint_report=fingerprint([*history,sample])
    print("STEAM_R21 "+json.dumps({"status":"SAMPLE_STORED","commit":commit,"path":path,"sha256":hashlib.sha256(raw).hexdigest(),"counts":{str(x["appid"]):x["ccu"] for x in sample["rows"]},"context":{str(x["appid"]):{k:{"status":x[k]["status"],"size":len(x[k].get("value",[]))} for k in ("news","achievements") if k in x} for x in sample["rows"]},"analysis":report,"behavioral_fingerprint":fingerprint_report},sort_keys=True),flush=True)
if __name__=="__main__":main()
