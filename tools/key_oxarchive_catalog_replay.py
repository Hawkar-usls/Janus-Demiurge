"""Read-only 0xArchive catalog-first historical trade replay; no orders or billing calls."""
import hashlib, json, os, time, urllib.request, urllib.parse
from datetime import datetime, timezone
from pathlib import Path

BASE="https://api.0xarchive.io"
WS="wss://api.0xarchive.io/ws"
TOKENS="GLM BTTC DOGS FDUSD NOT NEAR BNB SAGA LTC ENA SOL ETHFI DOGE SLP FLOKI SHIB PEPE USDT BCH ETH BTC".split()
START=1796515200000  # checked below
START=int(datetime(2026,12,6,tzinfo=timezone.utc).timestamp()*1000)
END=START+86400000
CHANNELS={"hyperliquid":"trades","hip3":"hip3_trades","spot":"spot_trades","lighter":"lighter_trades","rh-lighter":"rh_lighter_trades"}
FREE_LIMITS={50000,100000,150000,200000,250000,300000}
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None
OPENER=urllib.request.build_opener(NoRedirect())
def get(path,key=None):
    headers={"Accept":"application/json","0xArchive-Version":"2026-10-01"}
    if key: headers["X-API-Key"]=key
    with OPENER.open(urllib.request.Request(BASE+path,headers=headers),timeout=35) as r:
        raw=r.read(128*1024*1024+1)
        if len(raw)>128*1024*1024: raise ValueError("response cap")
        return json.loads(raw),dict((k.lower(),v) for k,v in r.headers.items()),hashlib.sha256(raw).hexdigest()
def rows(payload,legacy):
    if isinstance(payload,dict) and payload.get("success") is True:
        data=payload.get("data")
    elif isinstance(payload,dict):
        data=payload.get(legacy)
    else: raise ValueError("unknown response shape")
    if isinstance(data,dict): data=data.get(legacy)
    if not isinstance(data,list) or not data or not all(isinstance(x,dict) for x in data):
        raise ValueError("invalid catalog shape")
    return data
def quota(key):
    q=urllib.parse.urlencode({"interval":"1h","start":START,"end":START+3599999,"limit":1})
    _,h,_=get("/v1/hyperliquid/candles/BTC?"+q,key)
    return {k:int(h[k]) for k in ("x-credits-limit","x-credits-remaining","x-credits-used","x-ratelimit-limit")}
def free(q):
    return q["x-ratelimit-limit"]==15 and q["x-credits-limit"] in FREE_LIMITS and q["x-credits-remaining"]>=1000
def matches(token,row):
    sym=str(row.get("symbol",""))
    exchange=row.get("exchange")
    base=sym.rsplit(":",1)[-1].split("-",1)[0]
    aliases={"BTTC":{"BTT","BTTC"}}.get(token,{token})
    # Exact base only. No guessing multipliers or mapping unrelated assets.
    return exchange in CHANNELS and base.upper() in aliases
def iso_ms(s):
    return int(datetime.fromisoformat(s.replace("Z","+00:00")).timestamp()*1000)
def plan(symbols,caps):
    if not all("symbol" in r and "exchange" in r and isinstance(r.get("data_types"),list) for r in symbols):
        raise ValueError("catalog missing fields")
    if not all("venue" in r and "datatype" in r for r in caps):
        raise ValueError("capability missing fields")
    out={}
    for token in TOKENS:
        candidates=[]
        for s in symbols:
            if not matches(token,s): continue
            v=s["exchange"]; channel=CHANNELS[v]
            c=next((x for x in caps if x.get("venue")==v and x.get("datatype")=="trades"),{})
            coverage=s.get("coverage_by_type") or {}
            begin=coverage.get("trades")
            until=s.get("coverage_to")
            reason="ELIGIBLE"
            if "trades" not in s["data_types"]: reason="TRADES_NOT_CATALOGED"
            elif c.get("replay") is not True or channel not in (c.get("ws_channels") or []): reason="REPLAY_NOT_ADVERTISED"
            elif not begin: reason="TRADE_COVERAGE_UNKNOWN"
            elif iso_ms(begin)>START or (until and iso_ms(until)<END): reason="FULL_DAY_COVERAGE_NOT_PROVEN"
            candidates.append({"symbol":s["symbol"],"venue":v,"channel":channel,"coverage_from":begin,"coverage_to":until,"status":reason,"instrument":"spot" if v=="spot" or "-" in s["symbol"] else "derivative_or_venue_instrument"})
        out[token]=candidates
    return out
def replay(key,m,start,end,frame_cap,seconds):
    import websocket
    a={"start_ms":start,"end_ms":end,"frames":0,"historical_data_frames":0,"started":False,"completed":False}
    sha=hashlib.sha256(); ws=None; deadline=time.monotonic()+seconds
    try:
        ws=websocket.create_connection(WS+"?version=2026-10-01",timeout=10,header={"Authorization":"Bearer "+key},redirect_limit=0)
        ws.send(json.dumps({"op":"replay","channel":m["channel"],"symbol":m["symbol"],"start":start,"end":end,"speed":10}))
        while a["frames"]<frame_cap and time.monotonic()<deadline:
            ws.settimeout(max(.1,min(25,deadline-time.monotonic())))
            try: raw=ws.recv()
            except websocket.WebSocketTimeoutException: continue
            if not raw: break
            a["frames"]+=1
            msg=json.loads(raw)
            if not isinstance(msg,dict): continue
            kind=msg.get("type")
            if kind=="historical_data":
                a["historical_data_frames"]+=1
                sha.update(raw.encode() if isinstance(raw,str) else raw);sha.update(b"\n")
            elif kind=="replay_started": a["started"]=True
            elif kind=="replay_completed": a["completed"]=True;break
            elif kind in {"error","gap_detected","replay_stopped"}:
                a["terminal_type"]=kind
                code=msg.get("error_code") or msg.get("code")
                if code in {"invalid_symbol","unsupported_for_venue","insufficient_credits","rate_limited","forbidden","invalid_request","no_data","endpoint_unsupported","historical_depth_exceeded","historical_range_exceeded"}: a["error_code"]=code
                break
        a["status"]="PILOT_COMPLETE" if a["started"] and a["completed"] and a["historical_data_frames"] else ("EMPTY_COMPLETED" if a["completed"] else "INCOMPLETE")
    except Exception as e: a["status"]="HOLD";a["error_type"]=type(e).__name__
    finally:
        if ws:
            try: ws.close(timeout=1)
            except Exception: pass
        a["data_sha256"]=sha.hexdigest()
    return a
def main():
    p=Path("key-0xarchive-report.json")
    report={"schema":"janus.key.0xarchive.catalog_replay.v1","target_utc_day":"2026-12-06","mode":"catalog_and_60s_pilot_only","requested_tokens":TOKENS,"source":"0xArchive WebSocket","production_changed":False,"trading_operations":0,"status":"HOLD","tokens":{}}
    def save(): p.write_text(json.dumps(report,indent=2)+"\n")
    try:
        key=os.environ.get("OXARCHIVE_API_KEY","").strip()
        report["stage"]="symbols"; sy,_,sh=get("/v1/symbols"); report["catalog_sha256"]=sh
        report["stage"]="capabilities"; ca,_,ch=get("/v1/capabilities")
        report["stage"]="catalog_validation"
        report["catalog_sha256"]=sh; report["capabilities_sha256"]=ch
        markets=plan(rows(sy,"symbols"),rows(ca,"capabilities"))
        report["tokens"]={t:{"markets":ms,"status":"CATALOG_MATCH" if ms else "NO_EXACT_CATALOG_MATCH"} for t,ms in markets.items()}
        save()
        if not key or "\n" in key or "\r" in key: report["status"]="SECRET_UNAVAILABLE";return
        report["stage"]="quota"; q=quota(key);report["quota_before"]=q
        if not free(q): report["status"]="FREE_QUOTA_NOT_CONFIRMED";return
        report["stage"]="replay"
        for token,ms in markets.items():
            selected=next((m for m in sorted(ms,key=lambda m:(m["venue"]!="spot",m["venue"]!="hyperliquid",m["symbol"])) if m["status"]=="ELIGIBLE"),None)
            if not selected: continue
            q=quota(key)
            if not free(q) or q["x-credits-used"]-report["quota_before"]["x-credits-used"]>=50:
                report["status"]="FREE_BUDGET_GUARD";return
            a=replay(key,selected,START+12*3600000,START+12*3600000+60000,10000,35)
            report["tokens"][token]["selected_market"]=selected
            report["tokens"][token]["pilot"]=a
            report["tokens"][token]["status"]=a["status"]
            save()
            if a.get("error_code") in {"insufficient_credits","rate_limited","forbidden"}:
                report["status"]="PROVIDER_GUARD";return
            time.sleep(1)
        report["quota_after"]=quota(key)
        report["status"]="PILOT_FINISHED_NOT_FULL_DAY"
    except Exception as e:
        report["error_type"]=type(e).__name__
        if type(e) is ValueError and str(e) in {"response cap","unknown response shape","invalid catalog shape","catalog missing fields","capability missing fields"}: report["error_detail"]=str(e)
    finally: save()
if __name__=="__main__": main()
