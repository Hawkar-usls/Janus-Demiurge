"""R2.2 descriptive fingerprint, no inference of bot fraction.
Forecasts are computed only from prior observations. No network or credentials.
"""
import datetime as dt, math, statistics as st, json, random, os
from pathlib import Path
from tools.steam_observatory_r21 import APPS,UTC,Hold,values,utc,analyze,load_history,slot

def forecast(series):
    rows=[]
    for t,v in sorted(series.items()):
        prior=[x for k,x in series.items() if k<t and k.hour==t.hour and t-k<=dt.timedelta(days=28)]
        p=series.get(t-dt.timedelta(hours=1))
        if len(prior)<7 or p is None:continue
        pred=st.median(prior)
        rows.append({"hour":t.isoformat(),"actual":v,"forecast":pred,"persistence":p})
    if len(rows)<48:return {"status":"INSUFFICIENT_PAIRED_HISTORY","pairs":len(rows)}
    mae=lambda k:sum(abs(r[k]-r["actual"]) for r in rows)/len(rows)
    return {"status":"DESCRIPTIVE_BACKTEST","pairs":len(rows),"same_hour_mae":round(mae("forecast"),3),"persistence_mae":round(mae("persistence"),3),"future_labels_used":False}

def rhythm(series):
    groups={}
    longest=run=0;prev=None;last=None
    for t,v in sorted(series.items()):
        groups.setdefault(t.date(),[]).append(v)
        run=run+1 if last is not None and t-last==dt.timedelta(hours=1) and prev==v else 1
        longest=max(longest,run);prev=v;last=t
    full=[x for x in groups.values() if len(x)==24 and st.mean(x)>0]
    if len(full)<7:return {"status":"INSUFFICIENT_COMPLETE_DAYS","days":len(full),"longest_exact_repeat_hours":longest}
    amps=[(max(x)-min(x))/st.mean(x) for x in full]
    return {"status":"DESCRIPTIVE_ONLY","days":len(full),"median_relative_daily_amplitude":round(st.median(amps),5),"longest_exact_repeat_hours":longest,"flat_candidate":st.median(amps)<.05,"attribution":"UNDETERMINED"}

def event_response(series,event):
    h=slot(utc(event))
    # Match each hour after event with corresponding hour immediately before.
    pairs=[(series.get(h+dt.timedelta(hours=i-24)),series.get(h+dt.timedelta(hours=i))) for i in range(1,24)]
    pairs=[(a,b) for a,b in pairs if a is not None and b is not None and a>0]
    if len(pairs)<18:return {"status":"INSUFFICIENT_MATCHED_EVENT_HOURS","pairs":len(pairs)}
    return {"status":"DESCRIPTIVE_ASSOCIATION","pairs":len(pairs),"median_relative_change":round(st.median((b-a)/a for a,b in pairs),5),"causal_attribution":False}

def report(samples):
    base=analyze(samples)
    games=values(samples)
    result={}
    for app,series in games.items():
        events={}
        for s in samples:
            for r in s["rows"]:
                if r["appid"]!=app or r.get("news",{}).get("status")!="PASS":continue
                for n in r["news"]["value"]:events[n["id"]]=n
        result[str(app)]={"observations":len(series),"rhythm":rhythm(series),"forecast":forecast(series),"event_responses":[{"id":e["id"],"published_at":e["published_at"],**event_response(series,e["published_at"])} for e in sorted(events.values(),key=lambda e:e["published_at"],reverse=True)[:5]]}
    return {"status":"RESEARCH_ONLY","games":result,"r21":base,"verdict":"ARTIFICIAL_CCU_ATTRIBUTION_UNDETERMINED","hypothesis":"H1_MARVEL_RIVALS_ARTIFICIAL_CCU_INFLATION","empirical_sensitivity":None}

def synthetic(seed,n=60):
    """Screen flat-rhythm signature, not fraud. Organic flat and bots with cycle are negative controls for attribution."""
    rng=random.Random(seed);results={"flat_signature_detected":0,"flat_signature_missed":0,"cyclic_signature_detected":0,"cyclic_signature_not_detected":0}
    start=dt.datetime(2026,10,1,tzinfo=UTC)
    for i in range(n):
        flat=i%2==0; amplitude=rng.uniform(.0,.012) if flat else rng.uniform(.08,.35)
        base=rng.uniform(2000,90000);phase=rng.uniform(0,6.28)
        series={start+dt.timedelta(hours=h):round(base*(1+amplitude*math.sin(h*math.pi/12+phase)+rng.uniform(-.003,.003))) for h in range(14*24)}
        detected=rhythm(series)["flat_candidate"]
        k=("flat_signature_" if flat else "cyclic_signature_")+("detected" if detected else "missed" if flat else "not_detected")
        results[k]+=1
    return {"n":n,"results":results,"generator_seed":seed,"synthetic_signature_only":True,"bot_detection_calibrated":False}

if __name__=="__main__":
    samples=load_history(Path(os.environ["STEAM_DATA_ROOT"]),dt.datetime.now(UTC))
    print("STEAM_R22 "+json.dumps({"report":report(samples),"synthetic":synthetic(6212026)},sort_keys=True),flush=True)
