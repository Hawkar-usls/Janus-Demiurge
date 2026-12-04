"""R2.4: exploratory residual screening and consented cohort statistics.
No player discovery, profile requests, or person-level outputs.
"""
import datetime as dt, hashlib, json, math, statistics as st, urllib.request, urllib.error
from collections import Counter,deque
from tools.steam_observatory_r23_archive import parse,APPS,NoRedirect,UTC
TARGET=2767030
CONTROLS=(2357570,440)
EVENT_START=dt.datetime(2026,11,13,9,tzinfo=UTC)
EVENT_END=EVENT_START+dt.timedelta(hours=24)
H=dt.timedelta(hours=1)
MODELS=("persistence","previous_day","seasonal_delta","blend")

def event_mask(app,t):
    return app==TARGET and EVENT_START<=t<EVENT_END

def examine(series,app):
    history=deque(maxlen=72);residuals=deque(maxlen=168)
    errors=[];flags=[];choices=Counter();skipped=0
    for t,y in sorted(series.items()):
        p=series.get(t-H);d=series.get(t-24*H);dp=series.get(t-25*H)
        if any(x is None for x in (p,d,dp)):continue
        q=max(0,p+d-dp)
        predictions={"persistence":p,"previous_day":d,"seasonal_delta":q,"blend":(p+q)/2}
        if len(history)>=24:
            choice=min(MODELS,key=lambda m:sum(x[m] for x in history))
            pred=predictions[choice]
            resid=math.log1p(y)-math.log1p(pred)
            masked=event_mask(app,t)
            if masked:skipped+=1
            errors.append({"hour":t.isoformat(),"masked":masked,"adaptive":abs(y-pred),"persistence":abs(y-p),"choice":choice})
            choices[choice]+=1
            if len(residuals)>=48:
                center=st.median(residuals);mad=st.median(abs(x-center) for x in residuals)
                z=(resid-center)/max(.05,1.4826*mad)
                flags.append({"hour":t.isoformat(),"masked":masked,"z":round(z,4),"observed":y,"forecast":round(pred,2),"candidate":abs(z)>=5})
            if not masked:residuals.append(resid)
        if not event_mask(app,t):
            history.append({m:abs(y-v) for m,v in predictions.items()})
    def metrics(rows):
        if not rows:return {"n":0}
        return {"n":len(rows),"adaptive_mae":round(st.mean(r["adaptive"] for r in rows),3),"persistence_mae":round(st.mean(r["persistence"] for r in rows),3)}
    remaining=[r for r in flags if r["candidate"] and not r["masked"]]
    return {"all":metrics(errors),"outside_event_window":metrics([r for r in errors if not r["masked"]]),"selected_models":dict(choices),"event_hours":skipped,"screened_hours":len(flags),"event_candidates":sum(r["candidate"] and r["masked"] for r in flags),"residual_candidates":len(remaining),"top_residuals":sorted(remaining,key=lambda r:abs(r["z"]),reverse=True)[:5],"candidate_hours":[[r["hour"],"UP" if r["z"]>0 else "DOWN"] for r in remaining],"future_labels_used":False,"bot_attribution":"UNDETERMINED"}

def cohort_overlap(slots,*,complete=False,authorized=False):
    """Pseudonymous, consented or publisher-supplied tokens; aggregate only.
    A repeated token is not evidence of an artificial client.
    """
    if authorized is not True or complete is not True:return {"status":"HOLD_UNVERIFIED_COHORT"}
    if not isinstance(slots,list) or len(slots)<2:raise ValueError("slots")
    previous=None;prev_t=None;rows=[]
    for t,active in slots:
        if not isinstance(t,dt.datetime) or t.tzinfo is None or (prev_t is not None and t<=prev_t):raise ValueError("time order")
        if not isinstance(active,(set,frozenset)) or not all(isinstance(x,str) and 1<=len(x)<=128 for x in active):raise ValueError("invalid cohort")
        if len(active)<20:return {"status":"HOLD_SMALL_COHORT"}
        if previous is not None and t-prev_t==H:
            rows.append((len(previous&active)/len(previous|active),len(active-previous)/len(active)))
        previous=active;prev_t=t
    if not rows:return {"status":"HOLD_NO_ADJACENT_SLOTS"}
    return {"status":"DESCRIPTIVE_COHORT","pairs":len(rows),"median_jaccard":round(st.median(a for a,b in rows),4),"median_entrant_fraction":round(st.median(b for a,b in rows),4),"bot_attribution":"UNDETERMINED"}

def run():
    now=dt.datetime.now(UTC);out={}
    for app,name in APPS.items():
        url=f"https://steamcharts.com/app/{app}/chart-data.json"
        try:
            req=urllib.request.Request(url,headers={"Accept":"application/json","User-Agent":"JANUS-Research/2.4"})
            with urllib.request.build_opener(NoRedirect()).open(req,timeout=25) as r:raw=r.read(4000001)
            if len(raw)>4000000:raise ValueError("oversized")
            s=parse(raw,now)
            out[str(app)]={"name":name,"points":len(s),"source":url,"sha256":hashlib.sha256(raw).hexdigest(),**examine(s,app)}
        except urllib.error.HTTPError as e:out[str(app)]={"name":name,"status":"HTTP_HOLD","http":e.code}
        except Exception as e:out[str(app)]={"name":name,"status":"HOLD","error_type":type(e).__name__}
    target={tuple(x) for x in out[str(TARGET)].get("candidate_hours",[])}
    overlaps={str(a):len(target&{tuple(x) for x in out[str(a)].get("candidate_hours",[])}) for a in CONTROLS}
    for r in out.values():r.pop("candidate_hours",None)
    return {"games":out,"matched_control_candidate_overlaps":overlaps,"event_window":{"start":EVENT_START.isoformat(),"end":EVENT_END.isoformat(),"scope":"exploratory 24h, selected after R23"},"real_cohort":"HOLD_NO_AUTHORIZED_ROSTER","verdict":"NO_BOT_ATTRIBUTION_FROM_AGGREGATES","observed_at":now.isoformat()}
if __name__=="__main__":print("STEAM_R24 "+json.dumps(run(),sort_keys=True),flush=True)
