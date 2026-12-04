"""R3.1 daily aggregate-only corpus; adapted from R2.9/R3.0.
No raw telemetry or identities persisted. No individual predictions.
"""
import collections,datetime as dt,gzip,hashlib,io,json,os,random,re,urllib.request,urllib.error,urllib.parse,statistics as st
BASE="https://api.pubg.com/shards/steam/"
MAX_MATCHES=8
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None
def get(url,limit,token=None):
    u=urllib.parse.urlsplit(url)
    if u.scheme!="https" or u.hostname not in ("api.pubg.com","telemetry-cdn.pubg.com") or u.username or u.password or u.port not in (None,443):raise ValueError("host")
    if token and url!=BASE+"samples":raise ValueError("secret scope")
    headers={"Accept":"application/vnd.api+json","Accept-Encoding":"gzip","User-Agent":"JANUS-research/2.9"}
    if token:headers["Authorization"]="Bearer "+token
    with urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(url,headers=headers),timeout=25) as r:
        raw=r.read(limit+1)
        if len(raw)>limit:raise ValueError("compressed size")
        if r.headers.get("Content-Encoding","").lower()=="gzip" or raw[:2]==b"\x1f\x8b":
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:raw=f.read(limit+1)
            if len(raw)>limit:raise ValueError("expanded size")
        return json.loads(raw),hashlib.sha256(raw).hexdigest(),r.headers.get("X-RateLimit-Remaining")
def refs(d):
    items=d["data"]
    if isinstance(items,dict):items=items["relationships"]["matches"]["data"]
    elif len(items)==1 and "relationships" in items[0]:items=items[0]["relationships"]["matches"]["data"]
    ids=sorted({x["id"] for x in items if isinstance(x,dict) and isinstance(x.get("id"),str) and re.fullmatch(r"[0-9a-fA-F-]{36}",x["id"])})
    if not ids:raise ValueError("no references")
    return ids
def group(s):
    if not isinstance(s,str):return "unknown"
    if s.startswith("ai."):return "ai_prefix"
    if s.startswith("account."):return "account_prefix"
    return "unknown"

from pathlib import Path
import base64,math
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

REPO="Hawkar-usls/Janus-Demiurge"
DATA_REF="observatory/pubg-r31-data"
ROOT="observatory/pubg-r31"
UTC=dt.timezone.utc
MAX_DAYS=45
MAX_ROWS=160
MODES=("solo","duo","squad","solo-fpp","duo-fpp","squad-fpp","other")
DIGEST=re.compile(r"[a-f0-9]{64}")
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)
def day(x):
    t=dt.datetime.fromisoformat(x.replace("Z","+00:00"))
    if t.tzinfo is None:raise ValueError("timezone")
    return t.astimezone(UTC).date().isoformat()
def validate_row(r):
    if set(r)!={"match_key","match_sha256","telemetry_sha256","match_day","mode","cohorts","events","timestamp_reversals"}:raise ValueError("row schema")
    if any(not isinstance(r[k],str) or not DIGEST.fullmatch(r[k]) for k in ("match_key","match_sha256","telemetry_sha256")):raise ValueError("hash")
    dt.date.fromisoformat(r["match_day"])
    if r["mode"] not in MODES or set(r["cohorts"])!={"user","user_ai"}:raise ValueError("group")
    for c in r["cohorts"].values():
        if set(c)!={"eligible_slots","covered_slots","observed_minutes","vector"}:raise ValueError("group schema")
        a,b,m=[c[k] for k in ("eligible_slots","covered_slots","observed_minutes")]
        if any(type(x) is not int for x in (a,b,m)) or not 10<=b<=a<=200 or not 30<=m<=5*b:raise ValueError("coverage")
        v=c["vector"]
        if not isinstance(v,list) or len(v)!=3 or any(type(x) not in (float,int) or not math.isfinite(x) or x<0 for x in v) or max(v[:2])>1.000001 or v[2]>20:raise ValueError("features")
    if any(type(r[k]) is not int or not 0<=r[k]<=1000000 for k in ("events","timestamp_reversals")):raise ValueError("events")
    return r
def read_corpus(root):
    batches=[];rows=[];seen=set();samples=set()
    for f in sorted(root.glob("*.json")):
        if f.is_symlink() or f.stat().st_size>500000:raise ValueError("batch size")
        b=json.loads(f.read_text())
        if b["schema"]!="pubg.r31.batch.v1" or f.stem!=b["collection_day"]:raise ValueError("batch schema")
        dt.date.fromisoformat(b["collection_day"])
        if not DIGEST.fullmatch(b["sample_key"]) or b["sample_key"] in samples:raise ValueError("sample replay")
        samples.add(b["sample_key"]);batches.append(b)
        for r in b["rows"]:
            validate_row(r)
            if r["match_key"] in seen or r["match_day"]>b["collection_day"]:raise ValueError("duplicate or future match")
            seen.add(r["match_key"]);rows.append(r)
    if len(batches)>MAX_DAYS or len(rows)>MAX_ROWS:raise ValueError("corpus cap")
    return batches,rows
def split(rows):
    days=sorted({r["match_day"] for r in rows})
    if len(rows)<100 or len(days)<6:return None
    # Chronological whole-day holdout; no use of feature values to pick boundary.
    cut=days[max(3, min(len(days)-3, math.floor(.7*len(days))))]
    train=[r for r in rows if r["match_day"]<cut];test=[r for r in rows if r["match_day"]>=cut]
    if len(train)<60 or len(test)<20:return None
    return train,test,cut
def evaluate(rows):
    s=split(rows)
    if s is None:return {"status":"HOLD_CORPUS_OR_TEMPORAL_COVERAGE","matches":len(rows),"distinct_match_days":len({r["match_day"] for r in rows})}
    train,test,cut=s
    labels=("user","user_ai")
    v=[r["cohorts"][k]["vector"] for r in train for k in labels]
    mu=[st.mean(x[j] for x in v) for j in range(3)]
    scale=[max(st.pstdev(x[j] for x in v),1e-6) for j in range(3)]
    def norm(x):return [(a-b)/c for a,b,c in zip(x,mu,scale)]
    centers={k:[st.mean(norm(r["cohorts"][k]["vector"])[j] for r in train) for j in range(3)] for k in labels}
    totals=collections.Counter();modes={}
    for r in test:
        count=0
        for k in labels:
            d=[math.dist(norm(r["cohorts"][k]["vector"]),centers[a]) for a in labels]
            pred=None if abs(d[0]-d[1])<1e-9 else labels[d.index(min(d))]
            totals["ties"]+=pred is None;totals["correct"]+=pred==k
            totals["user_to_ai"]+=k=="user" and pred=="user_ai"
            totals["ai_to_user"]+=k=="user_ai" and pred=="user"
            count+=pred==k
        totals["both_correct"]+=count==2
        m=modes.setdefault(r["mode"],{"matches":0,"correct_cohorts":0})
        m["matches"]+=1;m["correct_cohorts"]+=count
    return {"status":"TEMPORAL_COHORT_EXAM_COMPLETE","cut_day":cut,"train_matches":len(train),"test_matches":len(test),"test_cohorts":2*len(test),"baseline_correct":len(test),"counts":dict(totals),"by_mode":modes,"individual_accuracy":None,"model_exported":False,"home_admission":False}
def store(batch,token):
    if not token:raise ValueError("storage token")
    path=ROOT+"/"+batch["collection_day"]+".json"
    url="https://api.github.com/repos/"+REPO+"/contents/"+path
    raw=canonical(batch).encode()
    payload={"message":"Append bounded PUBG aggregate research batch","branch":DATA_REF,"content":base64.b64encode(raw).decode()}
    req=urllib.request.Request(url,data=canonical(payload).encode(),method="PUT",headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","Content-Type":"application/json"})
    with urllib.request.build_opener(NoRedirect()).open(req,timeout=20) as r:
        reply=json.loads(r.read(1000001))
    return reply["commit"]["sha"],hashlib.sha256(raw).hexdigest()
def run():
    if os.getenv("GITHUB_REPOSITORY")!=REPO:raise ValueError("repo gate")
    batches,rows=read_corpus(Path(os.environ["PUBG_DATA_ROOT"]))
    now=dt.datetime.now(UTC);today=now.date().isoformat()
    initial=evaluate(rows)
    if initial["status"]=="TEMPORAL_COHORT_EXAM_COMPLETE" or len(batches)>=MAX_DAYS or len(rows)>=MAX_ROWS or now.date()>=dt.date(2027,1,19):
        return {"status":"COLLECTION_STOPPED","evaluation":initial,"batches":len(batches),"sample_requests":0}
    if any(b["collection_day"]==today for b in batches):return {"status":"ALREADY_COLLECTED_TODAY","matches":len(rows),"sample_requests":0}
    token=os.getenv("PUBG_TOKEN","").strip()
    if not token or not os.getenv("GITHUB_TOKEN"):raise ValueError("missing token")
    sample,sha,remaining=get(BASE+"samples",2000000,token);ids=refs(sample)
    sk=digest("\n".join(ids))
    if any(b["sample_key"]==sk for b in batches):return {"status":"UNCHANGED_SAMPLE","matches":len(rows),"sample_requests":1}
    seen={r["match_key"] for r in rows};selected=random.Random(int(sk[:16],16)).sample(ids,min(30,len(ids)))
    out=[];mr=tr=skipped=events=0;errors=[]
    for mid in selected:
        if tr>=8 or len(rows)+len(out)>=MAX_ROWS:break
        key=digest(mid.lower())
        if key in seen:continue
        seen.add(key)
        try:
            mr+=1;m,msha,_=get(BASE+"matches/"+mid,4000000)
            if m["data"]["id"].lower()!=mid.lower():raise ValueError("match mismatch")
            counts=collections.Counter(group(x.get("attributes",{}).get("stats",{}).get("playerId")) for x in m["included"] if x.get("type")=="participant")
            if min(counts["account_prefix"],counts["ai_prefix"])<10:skipped+=1;continue
            md=day(m["data"]["attributes"]["createdAt"])
            if md>today:raise ValueError("future match")
            assets={x["id"] for x in m["data"]["relationships"]["assets"]["data"]}
            urls=[x["attributes"]["URL"] for x in m["included"] if x.get("type")=="asset" and x.get("id") in assets]
            if len(urls)!=1:raise ValueError("asset")
            tr+=1;ev,tsha,_=get(urls[0],64*1024*1024);events+=len(ev)
            r=summarize(m,ev)
            if r is None:errors.append("HOLD_COHORT_COVERAGE");continue
            r.update(match_key=key,match_sha256=msha,telemetry_sha256=tsha,match_day=md)
            for c in r["cohorts"].values():c["vector"]=[round(x,6) for x in c["vector"]]
            validate_row(r);out.append(r)
        except urllib.error.HTTPError as e:
            errors.append("HTTP_"+str(e.code))
            if e.code in (403,429):break
        except Exception as e:errors.append(type(e).__name__)
    batch={"schema":"pubg.r31.batch.v1","collection_day":today,"sample_key":sk,"sample_sha256":sha,"rows":out,"requests":{"sample":1,"match":mr,"telemetry":tr},"events_received":events,"prefiltered":skipped,"errors":dict(collections.Counter(errors))}
    # One create-only commit; no retries and no raw response persistence.
    commit,bs=store(batch,os.environ["GITHUB_TOKEN"])
    result=evaluate(rows+out)
    return {"status":"BATCH_STORED","commit":commit,"batch_sha256":bs,"batch_day":today,"sample_requests":1,"match_requests":mr,"telemetry_requests":tr,"events_received":events,"prefiltered":skipped,"errors":batch["errors"],"new_matches":len(out),"total_matches":len(rows)+len(out),"batches":len(batches)+1,"evaluation":result,"remaining_rate":remaining,"individual_data_exported":False}
if __name__=="__main__":
    try:print("PUBG_R31 "+canonical(run()),flush=True)
    except Exception as e:
        print("PUBG_R31 "+canonical({"status":"HOLD","error_type":type(e).__name__}),flush=True);raise SystemExit(1)
