"""KEY cloud sensor: existing authorized free-plan key, no browser/OAuth token, no orders.
A short live control exam, not an unattended subscription or BTTC substitution."""
import os,json,hashlib,time,urllib.request,urllib.parse
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import Counter
BASE="https://api.0xarchive.io"
FREE_LIMITS={50000,100000,150000,200000,250000,300000}
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None
opener=urllib.request.build_opener(NoRedirect())
def now(): return datetime.now(timezone.utc).isoformat()
def query(path,key):
    headers={"Accept":"application/json","0xArchive-Version":"2026-10-01","X-API-Key":key}
    with opener.open(urllib.request.Request(BASE+path,headers=headers),timeout=20) as r:
        raw=r.read(1024*1024+1)
        if len(raw)>1024*1024: raise ValueError("oversize")
        return json.loads(raw),{k.lower():v for k,v in r.headers.items()},hashlib.sha256(raw).hexdigest()
def usage(h):
    return {k:int(h[k]) for k in ("x-credits-limit","x-credits-remaining","x-credits-used","x-ratelimit-limit")}
def free(q):
    return q["x-ratelimit-limit"]==15 and q["x-credits-limit"] in FREE_LIMITS and q["x-credits-remaining"]>0
def quota(key):
    day=(datetime.now(timezone.utc)-timedelta(days=2)).replace(hour=12,minute=0,second=0,microsecond=0)
    start=int(day.timestamp()*1000)
    q=urllib.parse.urlencode({"interval":"1h","start":start,"end":start+3599999,"limit":1})
    _,headers,sha=query("/v1/hyperliquid/candles/BTC?"+q,key)
    return usage(headers),sha
def stream(key,budget):
    import websocket
    stats={"symbol":"BTC","venue":"hyperliquid","channel":"trades","purpose":"live transport positive control; NOT BTTC","messages":0,"data_messages":0,"types":{},"status":"HOLD","first_received":None,"last_received":None}
    sha=hashlib.sha256();ws=None;types=Counter();start=time.monotonic()
    try:
        ws=websocket.create_connection("wss://api.0xarchive.io/ws?version=2026-10-01",timeout=8,header={"Authorization":"Bearer "+key},redirect_limit=0)
        ws.send(json.dumps({"op":"subscribe","channel":"trades","symbol":"BTC"}))
        while time.monotonic()-start<15 and stats["messages"]<budget:
            ws.settimeout(max(.1,min(3,15-(time.monotonic()-start))))
            try: raw=ws.recv()
            except websocket.WebSocketTimeoutException: continue
            if not raw: break
            stats["messages"]+=1
            if len(raw)>2*1024*1024: stats["status"]="RESPONSE_HOLD";break
            msg=json.loads(raw)
            if not isinstance(msg,dict): continue
            k=msg.get("type")
            if isinstance(k,str) and k in {"trade","trades","data","subscribed","subscription","error","pong","ping","snapshot","update","live_data"}: types[k]+=1
            if k=="error" or msg.get("error"):
                code=msg.get("error_code") or msg.get("code")
                stats["provider_code"]=code if code in {"forbidden","insufficient_credits","rate_limited","invalid_symbol","unsupported_for_venue","invalid_request","endpoint_unsupported"} else "UNKNOWN"
                stats["status"]="PROVIDER_HOLD";break
            # Acknowledgement is not market data. Accept only explicit trade payload shapes.
            payload=msg.get("data",msg.get("trades"))
            rows=payload if isinstance(payload,list) else [payload] if isinstance(payload,dict) else [msg] if k in {"trade","trades"} else []
            if (k in {"trade","trades","data","live_data","update"} or msg.get("channel")=="trades") and any(isinstance(x,dict) and any(y in x for y in ("price","px")) and any(y in x for y in ("size","sz","quantity","qty")) for x in rows):
                stats["data_messages"]+=1
                t=now();stats["first_received"]=stats["first_received"] or t;stats["last_received"]=t
                sha.update(raw.encode() if isinstance(raw,str) else raw);sha.update(b"\n")
            if stats["data_messages"]>=10:break
        if stats["status"]=="HOLD":stats["status"]="LIVE_DATA_PASS" if stats["data_messages"] else "NO_CONFIRMED_LIVE_PAYLOAD"
    except Exception as e: stats["error_type"]=type(e).__name__
    finally:
        if ws:
            try: ws.close(timeout=1)
            except Exception: pass
        stats["types"]=dict(types);stats["sha256"]=sha.hexdigest()
    return stats
def main():
    report={"schema":"janus.key.cloud_sensor.v1","time":now(),"source":"0xArchive REST + WS, official API key channel, distinct from hosted MCP","status":"HOLD","browser_required":False,"trading_operations":0,"native_training":False,"btcc_rows":0}
    try:
        key=os.environ.get("OXARCHIVE_API_KEY","").strip()
        if not key or "\n" in key or "\r" in key:report["status"]="SECRET_UNAVAILABLE";return
        q,sha=quota(key);report["quota_before"]=q;report["preflight_sha256"]=sha
        if not free(q):report["status"]="FREE_PLAN_NOT_CONFIRMED";return
        # Finite exam, not a daily policy limit. Provider bills each delivered message.
        budget=min(40,max(0,q["x-credits-remaining"]-2))
        if budget<1:report["status"]="FREE_QUOTA_HOLD";return
        report["live"]=stream(key,budget)
        report["status"]=report["live"]["status"]
        if report["status"]!="PROVIDER_HOLD":
            q2,_=quota(key);report["quota_after"]=q2;report["credit_delta_including_final_probe"]=q2["x-credits-used"]-q["x-credits-used"]
    except Exception as e:report["error_type"]=type(e).__name__
    finally:
        Path("key-cloud-sensor.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report,separators=(",",":")))
if __name__=="__main__":main()
