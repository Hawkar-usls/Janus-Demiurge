"""Bounded, aggregate-only PUBG telemetry pilot. No player profiling or exports."""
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
def analyze(match,events):
    if not isinstance(events,list) or len(events)>1000000:raise ValueError("event schema")
    included=match["included"];attrs=match["data"]["attributes"]
    participants={}
    for x in included:
        if x.get("type")!="participant":continue
        p=x.get("attributes",{}).get("stats",{});pid=p.get("playerId")
        if isinstance(pid,str) and pid:
            participants[pid]=group(pid)
    n=collections.Counter(participants.values())
    types=collections.Counter();observed=set();typed=collections.Counter();time_count=0;prev=None;backward=0
    for e in events:
        if not isinstance(e,dict):continue
        k=e.get("_T")
        if isinstance(k,str) and re.fullmatch(r"Log[A-Za-z0-9]{1,80}",k):types[k]+=1
        stamp=e.get("_D")
        try:
            t=dt.datetime.fromisoformat(stamp.replace("Z","+00:00"))
            if prev and t<prev:backward+=1
            prev=t;time_count+=1
        except (TypeError,ValueError,AttributeError):pass
        # Cross-check the explicit telemetry type where available, not behavior.
        for field in ("character","attacker","victim","killer"):
            c=e.get(field)
            if not isinstance(c,dict):continue
            pid=c.get("accountId")
            if not isinstance(pid,str) or pid not in participants:continue
            observed.add(pid)
            typ=c.get("type")
            if typ in ("user_ai","ai","user","player","human"):
                key=(pid,typ)
                typed[key]+=1
    cross=collections.Counter()
    for pid,typ in typed:
        cross[participants[pid]+":"+typ]+=1
    covered=collections.Counter(participants[p] for p in observed)
    return {"mode":attrs.get("gameMode") if attrs.get("gameMode") in ("solo","duo","squad","solo-fpp","duo-fpp","squad-fpp") else "other","duration_seconds":attrs.get("duration") if type(attrs.get("duration")) is int else None,"participant_counts":dict(n),"participants_seen_in_events":dict(covered),"type_crosscheck_distinct_pairs":dict(cross),"events":len(events),"distinct_event_types":len(types),"timestamp_parsed":time_count,"timestamp_reversals":backward,"event_type_counts":dict(types),"classification":"prefix proxy only; no attribution of unauthorized automation"}
def run():
    token=os.getenv("PUBG_TOKEN","").strip()
    if not token:return {"status":"SECRET_MISSING"}
    data,sha,remaining=get(BASE+"samples",2000000,token)
    ids=refs(data)
    selected=random.Random(291206).sample(ids,min(MAX_MATCHES,len(ids)))
    reports=[];errors=[];match_requests=telemetry_requests=0
    for i,mid in enumerate(selected):
        try:
            match_requests+=1
            m,msha,_=get(BASE+"matches/"+mid,4000000)
            assets={x["id"] for x in m["data"]["relationships"]["assets"]["data"]}
            urls=[x["attributes"]["URL"] for x in m["included"] if x.get("type")=="asset" and x.get("id") in assets]
            if len(urls)!=1:raise ValueError("asset")
            telemetry_requests+=1
            events,tsha,_=get(urls[0],64*1024*1024)
            report=analyze(m,events)
            report.update(match_sha256=msha,telemetry_sha256=tsha,slot=i)
            reports.append(report)
        except urllib.error.HTTPError as e:
            errors.append({"slot":i,"http":e.code})
            if e.code in (429,403):break
        except Exception as e:errors.append({"slot":i,"error_type":type(e).__name__})
    totals=collections.Counter()
    for r in reports:totals.update(r["participant_counts"])
    return {"status":"TELEMETRY_PILOT_PASS" if reports else "HOLD_NO_MATCHES","sample_references":len(ids),"sample_sha256":sha,"sample_rate_remaining":remaining,"sample_requests":1,"match_requests":match_requests,"telemetry_requests":telemetry_requests,"selected":len(selected),"successful_matches":len(reports),"participant_slots":dict(totals),"events":sum(r["events"] for r in reports),"matches":reports,"errors":errors,"player_queries":0,"individual_data_exported":False,"independent_accuracy":None,"model_training":False,"population_inference":False}
if __name__=="__main__":
    try:print("PUBG_R29 "+json.dumps(run(),sort_keys=True),flush=True)
    except Exception as e:
        print("PUBG_R29 "+json.dumps({"status":"HOLD","error_type":type(e).__name__}),flush=True)
        raise SystemExit(1)
