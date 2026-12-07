"""0xArchive free-only, read-only WebSocket replay receipt. No raw market data."""
import json, os, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone, timedelta
from pathlib import Path

REST="https://api.0xarchive.io/v1/hyperliquid/candles/BTC"
WS="wss://api.0xarchive.io/ws"
CAP=80
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

def execute():
    import websocket
    key=os.environ.get("OXARCHIVE_API_KEY","").strip()
    out={"schema":"janus.key.oxarchive.bttc.replay.probe.v1","status":"HOLD","utc_day":"2026-12-06","window_seconds":1,"attempts":[],"trade_or_billing_operations":0}
    if not key or "\n" in key or "\r" in key: return out
    start=1796558400000
    assert datetime.fromtimestamp(start/1000,timezone.utc).isoformat()=="2026-12-06T12:00:00+00:00"
    def quota():
        q=urllib.parse.urlencode({"interval":"1h","start":start,"end":start+3599999,"limit":1})
        req=urllib.request.Request(REST+"?"+q,headers={"X-API-Key":key,"Accept":"application/json"})
        with urllib.request.build_opener(NoRedirect()).open(req,timeout=10) as resp:
            return {k:int(resp.headers[k]) for k in ("x-credits-limit","x-credits-remaining","x-credits-used","x-ratelimit-limit") if (resp.headers.get(k) or "").isdecimal()}
    def safe(q):
        return q.get("x-ratelimit-limit")==15 and q.get("x-credits-limit",0) in (50000,100000,150000,200000,250000,300000) and q.get("x-credits-remaining",-1)>=500
    try:
        out["quota_before"]=quota()
        if not safe(out["quota_before"]): out["status"]="FREE_QUOTA_NOT_CONFIRMED";return out
        pairs=[("spot_trades","BTTC-USDT"),("spot_trades","BTT-USDC"),("trades","BTTC"),
               ("trades","BTT"),("trades","1000BTT"),("lighter_trades","BTT"),("rh_lighter_trades","BTT")]
        for channel,symbol in pairs:
            a={"channel":channel,"symbol":symbol,"data_messages":0,"started":False,"completed":False}
            out["attempts"].append(a)
            ws=None
            try:
                ws=websocket.create_connection(WS,timeout=7,header={"Authorization":"Bearer "+key},redirect_limit=0)
                ws.send(json.dumps({"op":"replay","channel":channel,"symbol":symbol,"start":start,"end":start+1000,"speed":10}))
                for _ in range(30):
                    frame=ws.recv()
                    if not frame: break
                    msg=json.loads(frame)
                    if not isinstance(msg,dict): continue
                    k=msg.get("type")
                    if k=="historical_data": a["data_messages"]+=1
                    elif k=="replay_started": a["started"]=True
                    elif k=="replay_completed": a["completed"]=True; break
                    elif k in {"error","gap_detected","replay_stopped"}:
                        c=str(msg.get("error_code") or msg.get("code") or "")
                        a["terminal_type"]=k
                        if c in {"invalid_symbol","symbol_not_found","not_found","unknown_symbol","insufficient_credits","rate_limited","unsupported_for_venue","invalid_request","forbidden","no_data","unknown_channel","invalid_channel"}: a["code"]=c
                        m=str(msg.get("message") or msg.get("error") or "").lower()
                        if "symbol" in m and any(x in m for x in ("invalid","unknown","not found","not supported","unrecognized")): a["meaning"]="SYMBOL_NOT_RECOGNIZED"
                        elif any(x in m for x in ("no data","no historical","no records","no trades")): a["meaning"]="NO_DATA_IN_PILOT_WINDOW"
                        break
            except Exception as e: a["error_type"]=type(e).__name__
            finally:
                if ws is not None: ws.close(timeout=1)
            if a["data_messages"]: break
            if a.get("code") in {"insufficient_credits","rate_limited","forbidden"}: break
        out["quota_after"]=quota()
        out["status"]="BTTC_DATA_RECEIVED" if any(x["data_messages"] for x in out["attempts"]) else "NO_BTTC_DATA_DELIVERED"
    except Exception as e: out["error_type"]=type(e).__name__
    return out

if __name__=="__main__":
    r=execute()
    Path("oxarchive-ws-receipt.json").write_text(json.dumps(r,indent=2)+"\n")
    print("OXARCHIVE_WS_RECEIPT",json.dumps(r))
