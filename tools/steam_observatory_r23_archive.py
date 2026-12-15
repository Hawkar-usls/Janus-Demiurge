"""R2.3 one-off retrospective archive exam, separate from native samples.
SteamCharts data is derived from Valve; not independent bot evidence.
No keys, no retries, no raw archive redistribution, no interpolation.
"""
import datetime as dt, hashlib,json,math,statistics as st,urllib.request,urllib.error
from tools.steam_observatory_r21 import UTC,NoRedirect,anomaly
from collections import Counter
from tools.steam_observatory_r22 import rhythm,forecast
APPS={2767030:"Marvel Rivals",367520:"Hollow Knight",1030300:"Silksong",2357570:"Overwatch 2",440:"Team Fortress 2"}
def diagnose(raw,now):
    d=json.loads(raw)
    if not isinstance(d,list) or len(d)>100000:raise ValueError("archive shape")
    ts=sorted({dt.datetime.fromtimestamp(r[0]/1000,UTC) for r in d if isinstance(r,list) and len(r)==2 and type(r[0]) is int})
    recent=[t for t in ts if now-dt.timedelta(days=30)<=t<=now]
    return {"all_points":len(ts),"recent_points":len(recent),"first":ts[0].isoformat() if ts else None,"last":ts[-1].isoformat() if ts else None,"recent_gap_seconds":Counter(int((b-a).total_seconds()) for a,b in zip(recent,recent[1:])).most_common(5),"recent_minute_offsets":Counter(t.minute for t in recent).most_common(5)}

def parse(raw,now):
    d=json.loads(raw)
    if not isinstance(d,list) or len(d)>100000:raise ValueError("archive shape")
    cutoff=now-dt.timedelta(days=30)
    out={};duplicates=set()
    for row in d:
        if not isinstance(row,list) or len(row)!=2:raise ValueError("point shape")
        ms,v=row
        if type(ms) is not int or type(v) not in (int,float) or not math.isfinite(v) or v<0:raise ValueError("point value")
        t=dt.datetime.fromtimestamp(ms/1000,UTC)
        if not cutoff<=t<=now:continue
        # The archive polls at 00–03 minutes past the hour. Bin only
        # observations within the first five minutes; never interpolate.
        if t.minute>=5:continue
        hour=t.replace(minute=0,second=0,microsecond=0)
        if hour in out:duplicates.add(hour)
        out[hour]=v
    for t in duplicates:out.pop(t)
    # Sparse daily/monthly archive points are excluded unless both adjacent
    # hour slots exist; require contiguous hourly runs of >= 24 readings.
    runs=[];run=[]
    for t in sorted(out):
        if run and t-run[-1]!=dt.timedelta(hours=1):runs.append(run);run=[]
        run.append(t)
    if run:runs.append(run)
    return {t:out[t] for run in runs if len(run)>=24 for t in run}
def assess(series):
    if not series:return {"status":"NO_QUALIFIED_HOURLY_SERIES","points":0}
    times=sorted(series)
    r=rhythm(series);f=forecast(series)
    zs=[(t,anomaly(series,t)) for t in times]
    eligible=[(t,a) for t,a in zs if a["status"] in ("CANDIDATE","WITHIN_SCREEN")]
    flags=[(t,a) for t,a in eligible if a["status"]=="CANDIDATE"]
    ranked=sorted(flags,key=lambda z:abs(z[1]["robust_z"]),reverse=True)
    return {"status":"DESCRIPTIVE_ARCHIVE_EXAM","points":len(series),"start":times[0].isoformat(),"end":times[-1].isoformat(),"min":min(series.values()),"max":max(series.values()),"rhythm":r,"forecast":f,"screened_hours":len(eligible),"candidate_hours":len(flags),"top_candidates":[{"hour":t.isoformat(),**a} for t,a in ranked[:5]],"candidate_times":[[t.isoformat(),a["direction"]] for t,a in flags],"bot_attribution":"UNDETERMINED"}
def run():
    now=dt.datetime.now(UTC);results={}
    for app,name in APPS.items():
        url=f"https://steamcharts.com/app/{app}/chart-data.json"
        try:
            req=urllib.request.Request(url,headers={"Accept":"application/json","User-Agent":"JANUS-Research/2.3"})
            with urllib.request.build_opener(NoRedirect()).open(req,timeout=25) as r:raw=r.read(4000001)
            if len(raw)>4000000:raise ValueError("archive oversized")
            series=parse(raw,now)
            results[str(app)]={"name":name,"source":url,"source_sha256":hashlib.sha256(raw).hexdigest(),"archive_diagnostic":diagnose(raw,now),**assess(series)}
        except urllib.error.HTTPError as e:results[str(app)]={"name":name,"source":url,"status":"HTTP_HOLD","http":e.code}
        except Exception as e:results[str(app)]={"name":name,"source":url,"status":"HOLD","error_type":type(e).__name__}
    target=results["2767030"];tset={tuple(v) for v in target.get("candidate_times",[])}
    overlaps={a:len(tset&{tuple(v) for v in r.get("candidate_times",[])}) for a,r in results.items() if a!="2767030" and r.get("status")=="DESCRIPTIVE_ARCHIVE_EXAM"}
    for r in results.values():r.pop("candidate_times",None)
    return {"schema":"janus.steam.archive.fingerprint.r23","observed_at":now.isoformat(),"games":results,"same_direction_candidate_overlaps":overlaps,"hour_assignment":"actual observation within first five minutes of UTC hour, duplicate bins rejected; no interpolation","source_scope":"third-party archive; same Valve upstream; separate from native collector","verdict":"NO_BOT_ATTRIBUTION_FROM_AGGREGATE_DATA"}
if __name__=="__main__":
    print("STEAM_R23 "+json.dumps(run(),sort_keys=True),flush=True)
