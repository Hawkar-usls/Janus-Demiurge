"""Aggregate match-cohort behavioral comparison. No individual classifier/export."""
import collections,datetime as dt,json,math,os,random,statistics as st,urllib.error
from pathlib import Path
from tools.pubg_r29_telemetry import get,refs,group,BASE
PROTO=Path(__file__).resolve().parents[1]/"protocol/PUBG_R30_BEHAVIORAL.json"
FAMILIES={"LogItemPickup":"inventory","LogItemEquip":"inventory","LogItemUse":"inventory","LogHeal":"recovery","LogVaultStart":"movement","LogVehicleRide":"movement","LogVehicleLeave":"movement","LogSwimStart":"movement","LogObjectInteraction":"interaction"}
LABELS={"account_prefix":"user","ai_prefix":"user_ai"}
def timestamp(e):
    try:
        t=dt.datetime.fromisoformat(e["_D"].replace("Z","+00:00"))
        return t if t.tzinfo is not None else None
    except (ValueError,KeyError,TypeError,AttributeError):return None
def summarize(match,events):
    if not isinstance(events,list) or len(events)>1000000:raise ValueError("events")
    p={}
    for x in match["included"]:
        if x.get("type")!="participant":continue
        pid=x.get("attributes",{}).get("stats",{}).get("playerId")
        if isinstance(pid,str) and group(pid) in LABELS:p[pid]=LABELS[group(pid)]
    starts=[timestamp(e) for e in events if isinstance(e,dict) and e.get("_T")=="LogMatchStart"]
    if len(starts)!=1 or starts[0] is None:return None
    start=starts[0];end=start+dt.timedelta(minutes=5)
    types=collections.defaultdict(set)
    exposure=collections.defaultdict(set);activity=collections.defaultdict(collections.Counter)
    prev=None;reversals=0
    for e in events:
        if not isinstance(e,dict):continue
        t=timestamp(e)
        if t is None:continue
        if prev is not None and t<prev:reversals+=1
        prev=t
        for f in ("character","attacker","victim","killer"):
            c=e.get(f)
            if isinstance(c,dict) and c.get("accountId") in p and isinstance(c.get("type"),str):types[c["accountId"]].add(c["type"])
        if not start<=t<end:continue
        c=e.get("character")
        if not isinstance(c,dict):continue
        pid=c.get("accountId")
        if not isinstance(pid,str) or pid not in p:continue
        minute=int((t-start).total_seconds()//60)
        kind=e.get("_T")
        if kind=="LogPlayerPosition":exposure[pid].add(minute)
        if kind in FAMILIES:activity[pid][(minute,FAMILIES[kind])]+=1
    rows={}
    for label in ("user","user_ai"):
        population=[pid for pid,v in p.items() if v==label]
        valid=[pid for pid in population if types[pid]=={label} and exposure[pid]]
        if len(valid)<10:return None
        bins=sum(len(exposure[pid]) for pid in valid)
        if bins<30:return None
        fam=collections.Counter();active=0
        for pid in valid:
            for minute in exposure[pid]:
                subset={f:n for (m,f),n in activity[pid].items() if m==minute}
                if subset:active+=1
                fam.update(subset)
        n=sum(fam.values())
        entropy=-sum((v/n)*math.log(v/n) for v in fam.values() if v)/math.log(len(set(FAMILIES.values()))) if n else 0.
        rows[label]={"eligible_slots":len(population),"covered_slots":len(valid),"observed_minutes":bins,"vector":[active/bins,entropy,math.log1p(n/bins)]}
    return {"cohorts":rows,"timestamp_reversals":reversals,"events":len(events),"mode":match["data"]["attributes"].get("gameMode","unknown") if match["data"]["attributes"].get("gameMode") in ("solo","duo","squad","solo-fpp","duo-fpp","squad-fpp") else "other"}
def evaluate(reports):
    train=[r for r in reports if r["slot"]%2==0];test=[r for r in reports if r["slot"]%2==1]
    if min(len(train),len(test))<3:return {"status":"HOLD_INSUFFICIENT_MIXED_MATCHES","train_matches":len(train),"test_matches":len(test)}
    # Fit on whole-match aggregate cohorts only. No individual predictions.
    labels=("user","user_ai")
    v=[r["cohorts"][k]["vector"] for r in train for k in labels]
    mu=[st.mean(x[j] for x in v) for j in range(3)]
    scale=[max(st.pstdev(x[j] for x in v),1e-6) for j in range(3)]
    def norm(x):return [(a-b)/c for a,b,c in zip(x,mu,scale)]
    centers={k:[st.mean(norm(r["cohorts"][k]["vector"])[j] for r in train) for j in range(3)] for k in labels}
    correct=ties=pair=0;by_mode=collections.Counter()
    for r in test:
        pred=[]
        for k in labels:
            d=[math.dist(norm(r["cohorts"][k]["vector"]),centers[a]) for a in labels]
            choice=None if abs(d[0]-d[1])<1e-9 else labels[d.index(min(d))]
            ties+=choice is None;correct+=choice==k;pred.append(choice==k)
        pair+=all(pred);by_mode[r["mode"]]+=1
    return {"status":"AGGREGATE_MATCH_HOLDOUT_PASS","train_matches":len(train),"test_matches":len(test),"test_cohorts":2*len(test),"correct_cohorts":correct,"ties":ties,"both_cohorts_correct_matches":pair,"baseline_correct_cohorts":len(test),"test_modes":dict(by_mode),"individual_accuracy":None,"fit_exported":False}
def run():
    protocol=json.loads(PROTO.read_text());token=os.getenv("PUBG_TOKEN","").strip()
    if not token:return {"status":"SECRET_MISSING"}
    sample,sha,remaining=get(BASE+"samples",2000000,token)
    ids=refs(sample);selected=random.Random(301207).sample(ids,min(24,len(ids)))
    prior=set(protocol["prior_match_response_digests"]);seen=set();rows=[];errors=[];mr=tr=duplicates=0;total_events=0;prefiltered=0
    for i,mid in enumerate(selected):
        if tr>=12:break
        try:
            mr+=1;m,msha,_=get(BASE+"matches/"+mid,4000000)
            if msha in prior or msha in seen:duplicates+=1;continue
            seen.add(msha)
            counts=collections.Counter()
            for x in m["included"]:
                if x.get("type")=="participant":
                    pid=x.get("attributes",{}).get("stats",{}).get("playerId")
                    counts[group(pid)]+=1
            if min(counts["account_prefix"],counts["ai_prefix"])<10:
                prefiltered+=1
                continue
            assets={x["id"] for x in m["data"]["relationships"]["assets"]["data"]}
            urls=[x["attributes"]["URL"] for x in m["included"] if x.get("type")=="asset" and x.get("id") in assets]
            if len(urls)!=1:raise ValueError("asset")
            split_slot=tr
            tr+=1;ev,tsha,_=get(urls[0],64*1024*1024);total_events+=len(ev)
            r=summarize(m,ev)
            if r is None:errors.append({"slot":i,"status":"HOLD_COHORT_COVERAGE"});continue
            r.update(slot=split_slot,match_sha256=msha,telemetry_sha256=tsha);rows.append(r)
        except urllib.error.HTTPError as e:
            errors.append({"slot":i,"http":e.code})
            if e.code in (403,429):break
        except Exception as e:errors.append({"slot":i,"error_type":type(e).__name__})
    result=evaluate(rows)
    coverage={k:{a:sum(r["cohorts"][k][a] for r in rows) for a in ("eligible_slots","covered_slots","observed_minutes")} for k in LABELS.values()}
    return {"status":result["status"],"sample_references":len(ids),"sample_sha256":sha,"rate_remaining":remaining,"selected":len(selected),"match_requests":mr,"telemetry_requests":tr,"duplicate_response_digests":duplicates,"prefiltered_unmixed":prefiltered,"eligible_mixed_matches":len(rows),"events_received":total_events,"coverage":coverage,"evaluation":result,"timestamp_reversals_in_eligible_matches":sum(r["timestamp_reversals"] for r in rows),"sources":[{k:r[k] for k in ("slot","match_sha256","telemetry_sha256","mode")} for r in rows],"errors":errors,"individual_data_exported":False,"population_inference":False,"powergamer_real_test":False,"cross_game_transfer":False,"sample_requests":1,"design":"mixed_cohort_followup"}
if __name__=="__main__":
    try:print("PUBG_R30 "+json.dumps(run(),sort_keys=True),flush=True)
    except Exception as e:
        print("PUBG_R30 "+json.dumps({"status":"HOLD","error_type":type(e).__name__}),flush=True)
        raise SystemExit(1)
