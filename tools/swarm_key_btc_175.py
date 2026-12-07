"""One owner-approved SWARM exam: 25+50+100 single-credit live BTC book tasks.
One shared authorized API key, no extra quota probes, no retries, no trading.
Each worker is a logical observation agent, not an independently trained LLM."""
import json,os,time,math,statistics,hashlib
from pathlib import Path
from collections import Counter
from key_0xarchive_cloud_sensor import query,usage,free,now
STAGES=(25,50,100)
ROUTE="/v1/hyperliquid/orderbook/BTC?depth=5"
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def book(payload):
    d=payload.get("data",payload) if isinstance(payload,dict) else None
    if not isinstance(d,dict):raise ValueError("book shape")
    if d.get("symbol",d.get("coin","BTC"))!="BTC":raise ValueError("market identity")
    levels=d.get("levels")
    bid=d.get("bids",levels[0] if isinstance(levels,list) and len(levels)==2 else None)
    ask=d.get("asks",levels[1] if isinstance(levels,list) and len(levels)==2 else None)
    def side(rows):
        if not isinstance(rows,list) or not rows or len(rows)>1000:raise ValueError("book levels")
        out=[]
        for r in rows:
            if isinstance(r,dict):p=float(r.get("price",r.get("px")));q=float(r.get("size",r.get("sz",r.get("quantity",r.get("qty")))))
            elif isinstance(r,list) and len(r)>=2:p,q=map(float,r[:2])
            else:raise ValueError("level schema")
            if not math.isfinite(p) or not math.isfinite(q) or p<=0 or q<=0:raise ValueError("level numeric")
            out.append([p,q])
        return out
    b=sorted(side(bid),reverse=True)[:5];a=sorted(side(ask))[:5]
    mid=(b[0][0]+a[0][0])/2
    if a[0][0]<b[0][0]:raise ValueError("crossed book")
    bv=sum(r[1] for r in b);av=sum(r[1] for r in a)
    return {"levels_sha256":digest([b,a]),"timestamp":d.get("timestamp",d.get("time",d.get("ts"))),"mid":mid,"spread_bps":(a[0][0]-b[0][0])/mid*10000,"imbalance":(bv-av)/(bv+av),"bid_levels":len(b),"ask_levels":len(a)}
def stats(rows):return {"n":len(rows),"mean":statistics.mean(rows) if rows else None}
def main():
    report={"schema":"janus.swarm.key.btc.live.quota.v1","status":"HOLD","start_utc":now(),"authorized_credits":175,"stages":[],"provider":"0xArchive","market":"Hyperliquid BTC perpetual","account_scope":"single shared free account","worker_type":"logical observation agent, one request, no external model","paid_operations":0,"trading_operations":0,"gs_changed":False,"first_credit_attribution":"published tariff; no extra preflight probe"}
    rows=[];seen=set();last_q=None;w=[0.,0.];pending=None;steps=0;stop=None
    try:
        if os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("one shot only")
        key=os.environ.get("OXARCHIVE_API_KEY","").strip()
        if not key:raise ValueError("key unavailable")
        for index,n in enumerate(STAGES,1):
            stage={"stage":index,"allocated":n,"attempted":0,"completed":0,"unique":0,"duplicates":0,"start_utc":now(),"status":"HOLD","loss":[],"baseline_loss":[]}
            report["stages"].append(stage);t0=time.monotonic();pending=None
            for i in range(n):
                # No concurrent billing race in the exam; one shared quota ledger.
                agent=f"JANUS-SWARM-BTC-S{index}-{i+1:03d}"
                item={"agent":agent,"stage":index,"reserved_credits":1,"issued_utc":now(),"status":"UNKNOWN"}
                rows.append(item);stage["attempted"]+=1;start=time.monotonic()
                try:
                    payload,headers,receipt=query(ROUTE,key);q=usage(headers)
                    item.update({"receipt_sha256":receipt,"quota":q,"rtt_ms":round((time.monotonic()-start)*1000,2)})
                    if not free(q):raise ValueError("free plan not confirmed")
                    if last_q is None:report["first_quota_after_request"]=q
                    else:
                        delta=q["x-credits-used"]-last_q["x-credits-used"];item["account_used_delta"]=delta
                        if delta!=1 or q["x-credits-limit"]!=last_q["x-credits-limit"]:raise ValueError("account credit delta not isolated one")
                    last_q=q
                    obs=book(payload);item["observation"]=obs;stage["completed"]+=1
                    if obs["levels_sha256"] in seen:
                        item["status"]="DUPLICATE_BOOK";stage["duplicates"]+=1
                    else:
                        seen.add(obs["levels_sha256"]);stage["unique"]+=1;item["status"]="OBSERVED"
                        if pending is not None:
                            y=10000*math.log(obs["mid"]/pending["mid"])
                            err=y-pending["forecast"]
                            stage["loss"].append(abs(err));stage["baseline_loss"].append(abs(y))
                            x=pending["x"];grad=max(-2,min(2,err))
                            w=[max(-3,min(3,v+.01*grad*f)) for v,f in zip(w,x)];steps+=1
                        x=[1.,obs["imbalance"]];prediction=sum(a*b for a,b in zip(w,x))
                        pending={"mid":obs["mid"],"x":x,"forecast":prediction}
                        item["forecast_bps_next_unique_snapshot"]=prediction
                        item["forecast_sha256"]=digest({"agent":agent,"receipt":receipt,"forecast":prediction,"weights":w})
                        print("SWARM_PRECOMMIT "+json.dumps({"agent":agent,"forecast_sha256":item["forecast_sha256"]}),flush=True)
                    if q["x-credits-remaining"]<sum(STAGES)-len(rows):raise ValueError("quota reserve insufficient")
                except Exception as e:
                    item["error_type"]=type(e).__name__;item["reason"]=str(e)[:100] if type(e) is ValueError else None
                    if hasattr(e,"code"):item["http"]=e.code
                    stop=item["reason"] or item["error_type"];break
                finally:
                    # <=4 request starts/sec, even with very fast responses.
                    time.sleep(max(0,.25-(time.monotonic()-start)))
            stage["seconds"]=round(time.monotonic()-t0,3);stage["end_utc"]=now()
            stage["metrics"]={"mae_bps":stats(stage.pop("loss")),"persistence_mae_bps":stats(stage.pop("baseline_loss"))}
            stage["status"]="PASS" if not stop and stage["completed"]==n else "HOLD"
            print("SWARM_STAGE "+json.dumps(stage,separators=(",",":")),flush=True)
            if stop:break
        report["status"]="THREE_STAGE_COMPLETE" if not stop and len(rows)==175 and all(s["status"]=="PASS" for s in report["stages"]) else "HOLD"
    except Exception as e:stop=type(e).__name__
    finally:
        report.update({"stop_reason":stop,"attempted":len(rows),"unique_books":len(seen),"model_updates":steps,"weights":w,"last_quota":last_q,"end_utc":now(),"ledger_sha256":digest(rows),"admission":"HOLD"})
        first=report.get("first_quota_after_request")
        report["account_delta_after_first"]=last_q["x-credits-used"]-first["x-credits-used"] if first and last_q else None
        report["measured_plus_first_tariff_estimate"]=report["account_delta_after_first"]+1 if report["account_delta_after_first"] is not None else None
        Path("swarm-btc-report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        Path("swarm-btc-ledger.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
        print("SWARM_REPORT "+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if report["status"]!="THREE_STAGE_COMPLETE":raise SystemExit(2)
if __name__=="__main__":main()
