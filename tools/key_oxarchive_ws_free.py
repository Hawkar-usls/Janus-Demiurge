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
    before=after=None
    t=datetime.now(timezone.utc).replace(hour=12,minute=0,second=0,microsecond=0)-timedelta(days=1)
    start=int(t.timestamp()*1000)
    out={"schema":"janus.key.oxarchive.websocket.free.v1","window_start":t.isoformat(),
         "window_seconds":1,"symbol":"BTC","venue":"hyperliquid","channel":"trades","wire_frame_cap":CAP,
         "authenticated_rest_reads":0,"websocket_attempts":0,"replay_started":False,
         "replay_completed":False,"data_messages":0,"trade_or_billing_operations":0}
    def quota():
        q=urllib.parse.urlencode({"interval":"1h","start":start,"end":start+3599999,"limit":1})
        req=urllib.request.Request(REST+"?"+q,headers={"X-API-Key":key,"Accept":"application/json"})
        out["authenticated_rest_reads"]+=1
        with urllib.request.build_opener(NoRedirect()).open(req,timeout=12) as resp:
            return {k:int(resp.headers[k]) for k in ("x-credits-limit","x-credits-remaining","x-credits-used","x-ratelimit-limit") if (resp.headers.get(k) or "").isdecimal()}
    def free(q):
        return q.get("x-ratelimit-limit")==15 and q.get("x-credits-limit",0) in (50000,100000,150000,200000,250000,300000) and q.get("x-credits-remaining",-1)>=100
    try:
        if not key or "\n" in key or "\r" in key: raise ValueError("credential unavailable")
        before=quota()
        if not free(before):
            out["status"]="FREE_QUOTA_NOT_CONFIRMED"
            return out
        out["websocket_attempts"]=1
        ws=websocket.create_connection(WS,timeout=10,header={"Authorization":"Bearer "+key},redirect_limit=0)
        try:
            out["socket_connected"]=True
            ws.send(json.dumps({"op":"replay","channel":"trades","symbol":"BTC","start":start,"end":start+1000,"speed":10}))
            deadline=time.monotonic()+20
            for _ in range(CAP):
                if time.monotonic()>=deadline: break
                ws.settimeout(min(4,max(.1,deadline-time.monotonic())))
                frame=ws.recv()
                if not frame: break
                msg=json.loads(frame)
                if not isinstance(msg,dict): continue
                k=msg.get("type")
                if k=="historical_data": out["data_messages"]+=1
                elif k=="replay_started": out["replay_started"]=True
                elif k=="replay_completed":
                    out["replay_completed"]=True; break
                elif k in {"error","gap_detected","replay_stopped"}:
                    code=msg.get("error_code")
                    out["end_reason"]=code if code in {"insufficient_credits","rate_limited","forbidden","unsupported_for_venue","invalid_request"} else k
                    break
        finally:
            ws.close(timeout=1)
        out["status"]="REPLAY_COMPLETE" if out["replay_completed"] and out["data_messages"] else "REPLAY_INCOMPLETE"
    except urllib.error.HTTPError as e:
        out["status"]="HTTP_HOLD"; out["http_status"]=e.code
    except websocket.WebSocketBadStatusException as e:
        out["status"]="WS_HANDSHAKE_HOLD"; out["http_status"]=e.status_code
    except Exception as e:
        out["status"]="HOLD"; out["error_type"]=type(e).__name__
    finally:
        if out.get("socket_connected"):
            try:
                time.sleep(12)
                after=quota()
                if free(after) and after["x-credits-remaining"]-before["x-credits-remaining"]<49000:
                    time.sleep(24)
                    after=quota()
            except Exception as e: out["post_quota_error_type"]=type(e).__name__
        out["quota_before"]=before; out["quota_after"]=after
        if isinstance(before,dict) and isinstance(after,dict):
            out["allowance_delta"]=after.get("x-credits-limit",0)-before.get("x-credits-limit",0)
            out["remaining_delta"]=after.get("x-credits-remaining",0)-before.get("x-credits-remaining",0)
            out["bonus_50k_consistent"]=out["allowance_delta"]==50000 and 49000<=out["remaining_delta"]<=50000
    return out

if __name__=="__main__":
    r=execute()
    Path("oxarchive-ws-receipt.json").write_text(json.dumps(r,indent=2)+"\n")
    print("OXARCHIVE_WS_RECEIPT",json.dumps(r))
