"""Public trade-by-trade daily replay and bounded free 0xArchive samples."""
import csv, hashlib, io, json, os, re, sys, time, tempfile, shutil, zipfile
import urllib.request, urllib.error, urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal as D
from pathlib import Path

DAY="2026-12-06"
TS=int(datetime.fromisoformat(DAY+"T00:00:00+00:00").timestamp())
ASSETS="GLM BTTC DOGS FDUSD NOT NEAR BNB SAGA LTC ENA SOL ETHFI DOGE SLP FLOKI SHIB PEPE USDT BCH ETH BTC".split()
ROOT="https://data.binance.vision/data/spot/daily"
def options(asset):
    if asset=="USDT": return [("USDCUSDT","USDT is quote asset; interpret as inverse stablecoin pair, not USDT/USDT")]
    return [(asset+q,"direct") for q in ("USDT","USDC","FDUSD") if asset!=q]
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None
def rest(url, headers=None, timeout=22):
    return urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(url,headers=headers or {}),timeout=timeout)
def archive(folder,stem,cap):
    url=f"{ROOT}/{folder}/{stem}.zip"
    with rest(url+".CHECKSUM") as r: expected=r.read(512).decode().split()[0].lower()
    assert re.fullmatch(r"[0-9a-f]{64}",expected)
    f=tempfile.TemporaryFile()
    try:
        with rest(url,timeout=45) as r:
            h=hashlib.sha256(); size=0
            while True:
                part=r.read(1<<20)
                if not part: break
                size+=len(part)
                if size>cap: raise ValueError("ZIP_BUDGET")
                h.update(part);f.write(part)
        assert size and h.hexdigest()==expected,"SHA256_MISMATCH"
        f.seek(0);z=zipfile.ZipFile(f);info=z.getinfo(stem+".csv")
        if info.file_size>1_800_000_000: raise ValueError("CSV_BUDGET")
        return f,z,info,{"url":url,"sha256":expected,"bytes":size}
    except BaseException:
        f.close();raise
def kline(pair):
    f,z,i,receipt=archive(f"klines/{pair}/1m",f"{pair}-1m-{DAY}",4_000_000)
    with f,z,z.open(i) as stream:
        rows=list(csv.reader(io.TextIOWrapper(stream)))
    rows=[r for r in rows if r and r[0].isdigit()]
    assert [int(r[0]) for r in rows]==list(range(TS*1000000,(TS+86400)*1000000,60000000))
    return {"archive":receipt,"minute_bars":len(rows),"count":sum(int(r[8]) for r in rows),"base_volume":str(sum(D(r[5]) for r in rows)),"quote_volume":str(sum(D(r[7]) for r in rows)),"open":rows[0][1],"high":str(max(D(r[2]) for r in rows)),"low":str(min(D(r[3]) for r in rows)),"close":rows[-1][4],"hourly_count":[sum(int(r[8]) for r in rows[k:k+60]) for k in range(0,1440,60)]}
def trade(pair):
    f,z,i,receipt=archive(f"trades/{pair}",f"{pair}-trades-{DAY}",240_000_000)
    first=last=t0=t1=None;n=gaps=0;vol=qv=D(0); hourly=[0]*24
    with f,z,z.open(i) as stream:
        for r in csv.reader(io.TextIOWrapper(stream)):
            if not r or (not n and r[0].lower() in {"id","trade_id"}): continue
            assert len(r)==7
            idx,t=int(r[0]),int(r[4])
            assert TS*1000000<=t<(TS+86400)*1000000
            if last is None: first,t0=idx,t
            else:
                assert idx>last and t>=t1
                gaps+=idx-last-1
            last,t1=idx,t;n+=1;vol+=D(r[2]);qv+=D(r[3]);hourly[(t//1000000-TS)//3600]+=1
    return {"archive":receipt,"count":n,"first_id":first,"last_id":last,"id_gaps":gaps,"first_utc_us":t0,"last_utc_us":t1,"base_volume":str(vol),"quote_volume":str(qv),"hourly_count":hourly}
def why(e): return f"HTTP_{e.code}" if isinstance(e,urllib.error.HTTPError) else (str(e) if str(e) in {"ZIP_BUDGET","CSV_BUDGET","SHA256_MISMATCH"} else type(e).__name__)
def binrow(a):
    result={"asset":a,"pair_attempts":[]}
    for pair,note in options(a):
        try: k=kline(pair)
        except Exception as e:
            result["pair_attempts"].append({"pair":pair,"status":why(e)});continue
        result.update(pair=pair,pair_note=note,minute=k)
        try:
            t=trade(pair);result["trades"]=t
            result["count_match"]=t["count"]==k["count"]
            result["volumes_match"]=D(t["base_volume"])==D(k["base_volume"]) and D(t["quote_volume"])==D(k["quote_volume"])
            result["hourly_count_match"]=t["hourly_count"]==k["hourly_count"]
            result["status"]="FULL_TRADES_VERIFIED" if not t["id_gaps"] and result["hourly_count_match"] and result["count_match"] and result["volumes_match"] else "TRADE_RECONCILIATION_HOLD"
        except Exception as e: result.update(status="MINUTE_ARCHIVE_ONLY",trade_error=why(e))
        return result
    return {**result,"status":"BINANCE_ARCHIVE_UNAVAILABLE"}
def binance():
    with ThreadPoolExecutor(max_workers=6) as pool: rows=list(pool.map(binrow,ASSETS))
    return {"venue":"Binance Spot public archives","utc_day":DAY,"status_counts":dict(Counter(x["status"] for x in rows)),"positions":rows,"authenticated_requests":0}
def oxarchive():
    import websocket
    out={"utc_day":DAY,"purpose":"short WebSocket coverage and replay check, not full day", "window_seconds":5,"status":"HOLD","positions":[]}
    key=os.environ.get("OXARCHIVE_API_KEY","").strip()
    if not key or "\n" in key or "\r" in key: return out
    start=(TS+43200)*1000
    def quota():
        q=urllib.parse.urlencode({"interval":"1h","start":start,"end":start+3599999,"limit":1})
        with rest("https://api.0xarchive.io/v1/hyperliquid/candles/BTC?"+q,{"X-API-Key":key},12) as r:
            return {k:int(r.headers[k]) for k in ("x-credits-limit","x-credits-remaining","x-credits-used","x-ratelimit-limit") if (r.headers.get(k) or "").isdecimal()}
    try:
        out["quota_before"]=q=quota()
        if q.get("x-ratelimit-limit")!=15 or q.get("x-credits-limit") not in (50000,100000,150000,200000,250000,300000) or q.get("x-credits-remaining",0)<5000:
            out["status"]="FREE_QUOTA_NOT_CONFIRMED";return out
    except Exception as e: out["error"]=why(e);return out
    alternates={"SHIB":[("trades","kSHIB"),("lighter_trades","1000SHIB")],"PEPE":[("trades","kPEPE"),("lighter_trades","1000PEPE")],"FLOKI":[("lighter_trades","1000FLOKI"),("trades","kFLOKI")],"NOT":[("lighter_trades","1000NOT"),("trades","NOT")],"BTTC":[("trades","BTT")],"USDT":[("spot_trades","USDT-USDC")],"FDUSD":[("spot_trades","FDUSD-USDC")]}
    def one(a):
        st={"asset":a,"attempts":[]}
        for c,s in alternates.get(a,[("trades",a),("lighter_trades",a)]):
            x={"channel":c,"symbol":s,"messages":0,"completed":False,"started":False};st["attempts"].append(x)
            w=None
            try:
                w=websocket.create_connection("wss://api.0xarchive.io/ws",timeout=6,header={"Authorization":"Bearer "+key},redirect_limit=0)
                w.send(json.dumps({"op":"replay","channel":c,"symbol":s,"start":start,"end":start+5000,"speed":10}))
                for _ in range(41):
                    frame=w.recv()
                    if not frame: break
                    msg=json.loads(frame)
                    if not isinstance(msg,dict): continue
                    t=msg.get("type")
                    if t=="historical_data": x["messages"]+=1
                    elif t=="replay_started": x["started"]=True
                    elif t=="replay_completed": x["completed"]=True;break
                    elif t in ("error","gap_detected","replay_stopped"):
                        x["terminal_type"]=t
                        cd=msg.get("error_code") or msg.get("code")
                        if cd in {"invalid_symbol","symbol_not_found","unknown_symbol","forbidden","unsupported_for_venue","rate_limited","insufficient_credits","no_data","unknown_channel","invalid_channel","invalid_request"}: x["code"]=cd
                        break
            except Exception as e: x["error"]=why(e)
            finally:
                if w is not None: w.close(timeout=1)
            if x["messages"] or x.get("code") in {"rate_limited","insufficient_credits"}: break
            time.sleep(.18)
        st["status"]="DATA_RECEIVED" if any(x["messages"] for x in st["attempts"]) else "ACCEPTED_NO_TRADES_IN_WINDOW" if any(x["completed"] for x in st["attempts"]) else "NO_DATA_OR_REJECTED"
        return st
    # Keep one connection at a time; free accounts support limited concurrency.
    for a in ASSETS:
        st=one(a);out["positions"].append(st)
        if any(x.get("code") in {"rate_limited","insufficient_credits"} for x in st["attempts"]):
            out["status"]="LIMIT_STOP";break
    else: out["status"]="SAMPLES_FINISHED"
    try: out["quota_after"]=quota()
    except Exception as e: out["post_quota_error"]=why(e)
    out["status_counts"]=dict(Counter(x["status"] for x in out["positions"]))
    return out
if __name__=="__main__":
    which=sys.argv[1]
    report={"binance":binance,"oxarchive":oxarchive}[which]()
    Path(which+".json").write_text(json.dumps(report,indent=2)+"\n")
    print("JANUS_WATCHLIST",which,json.dumps({k:v for k,v in report.items() if k!="positions"}))
