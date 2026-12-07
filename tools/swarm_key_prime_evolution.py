"""One owner-approved SWARM exam: adaptive prime cohorts single-credit live BTC book tasks.
One shared authorized API key, no extra quota probes, no retries, no trading.
Each worker is a logical observation agent, not an independently trained LLM."""
import json,os,time,math,statistics,hashlib
from pathlib import Path
from collections import Counter,deque
from key_0xarchive_cloud_sensor import query,usage,free,now
# Verified predecessor reports, pinned at experiment construction.
PREVIOUS_FIXED=(25,50,100)
PREVIOUS_FIXED_UNIQUE=(13,24,42)
PREVIOUS_PRIME=(23,47,97)
PREVIOUS_PRIME_UNIQUE=(17,36,74)
SOURCE_RECEIPT="e7afc9cc96d7fa193bcce473ce95309bb9f861c1"
def prime(n):
    return n>=2 and all(n%i for i in range(2,math.isqrt(n)+1))
def next_prime(n):
    n=max(2,n)
    while not prime(n):n+=1
    return n
def choose(n,old_u,new_u,best):
    # Relative percent growth; all comparisons between observed, nonzero utilities.
    if not prime(n) or not prime(best) or not 0<=new_u<=1 or not 0<old_u<=1:raise ValueError("invalid history")
    growth=100*(new_u/old_u-1)
    if growth>10:target=next_prime(math.ceil(n*1.25))
    elif growth>=5:target=next_prime(math.ceil(n*1.10))
    elif growth>1e-10:target=next_prime(n+1)
    elif growth>=-1e-10:target=n
    else:target=best
    return target,growth
DECISIONS=[{"stage":i+1,"current":n,"prior_utility":PREVIOUS_FIXED_UNIQUE[i]/PREVIOUS_FIXED[i],"current_utility":PREVIOUS_PRIME_UNIQUE[i]/n,"next":choose(n,PREVIOUS_FIXED_UNIQUE[i]/PREVIOUS_FIXED[i],PREVIOUS_PRIME_UNIQUE[i]/n,n)[0],"growth_pct":choose(n,PREVIOUS_FIXED_UNIQUE[i]/PREVIOUS_FIXED[i],PREVIOUS_PRIME_UNIQUE[i]/n,n)[1]} for i,n in enumerate(PREVIOUS_PRIME)]
STAGES=tuple(x["next"] for x in DECISIONS)
BUDGET=sum(STAGES)
AUTHORIZED_MAX=215
assert STAGES==(29,59,127) and BUDGET<=AUTHORIZED_MAX and all(map(prime,STAGES))
assert choose(23,.5,.5,23)[0]==23 and choose(29,.6,.5,23)[0]==23 and choose(23,.5,.52,23)[0]==29 and choose(23,.5,.53,23)[0]==29
MIN_INTERVAL=.25
MAX_INTERVAL=1.25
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
    report={"schema":"janus.swarm.key.btc.prime.evolution.v1","status":"HOLD","start_utc":now(),"authorized_credits":BUDGET,"prime_decisions":DECISIONS,"parent_registry_commit":SOURCE_RECEIPT,"policy":{"m2r":"increase interval after duplicate, decrease after novelty","min_seconds":MIN_INTERVAL,"max_seconds":MAX_INTERVAL,"baseline_guard":"use trained predictor only if prior 12 settled losses beat persistence by 5%"},"comparison":"previous 23/47/97 adaptive exam; different market window, descriptive only","stages":[],"provider":"0xArchive","market":"Hyperliquid BTC perpetual","account_scope":"single shared free account","worker_type":"logical observation agent, one request, no external model","paid_operations":0,"trading_operations":0,"gs_changed":False,"first_credit_attribution":"published tariff; no extra preflight probe","inherited_state":{"weights":[-0.08629508713373694,0.05737982949297924],"interval":0.77348177031924,"novelty_ema":0.6979191073683346,"guard_history":"reset; must requalify on new settled forecasts"}}
    rows=[];seen=set();last_q=None;w=[-0.08629508713373694,0.05737982949297924];pending=None;steps=0;stop=None;interval=0.77348177031924;recent=deque(maxlen=12);selected_steps=0;novelty_ema=0.6979191073683346
    try:
        if os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("one shot only")
        key=os.environ.get("OXARCHIVE_API_KEY","").strip()
        if not key:raise ValueError("key unavailable")
        for index,n in enumerate(STAGES,1):
            stage={"stage":index,"allocated":n,"attempted":0,"completed":0,"unique":0,"duplicates":0,"start_utc":now(),"status":"HOLD","loss":[],"baseline_loss":[],"selected_loss":[],"intervals":[],"model_selected":0}
            report["stages"].append(stage);t0=time.monotonic();pending=None
            for i in range(n):
                # No concurrent billing race in the exam; one shared quota ledger.
                agent=f"JANUS-SWARM-BTC-S{index}-{i+1:03d}"
                item={"agent":agent,"stage":index,"reserved_credits":1,"issued_utc":now(),"status":"UNKNOWN"}
                rows.append(item);stage["attempted"]+=1;start=time.monotonic();stage["intervals"].append(interval);item["scheduled_interval_seconds"]=interval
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
                        novelty_ema=.85*novelty_ema
                        interval=min(MAX_INTERVAL,interval*1.25)
                    else:
                        seen.add(obs["levels_sha256"]);stage["unique"]+=1;item["status"]="OBSERVED"
                        novelty_ema=.85*novelty_ema+.15
                        interval=max(MIN_INTERVAL,interval*.94)
                        if pending is not None:
                            y=10000*math.log(obs["mid"]/pending["mid"])
                            err=y-pending["forecast"]
                            stage["loss"].append(abs(err));stage["baseline_loss"].append(abs(y))
                            stage["selected_loss"].append(abs(y-pending["selected"]))
                            recent.append((abs(err),abs(y)))
                            selected_steps+=int(pending["use_model"])
                            x=pending["x"];grad=max(-2,min(2,err))
                            w=[max(-3,min(3,v+.01*grad*f)) for v,f in zip(w,x)];steps+=1
                        x=[1.,obs["imbalance"]];prediction=sum(a*b for a,b in zip(w,x))
                        use_model=len(recent)==12 and sum(v[0] for v in recent)<.95*sum(v[1] for v in recent)
                        selected=prediction if use_model else 0.
                        stage["model_selected"]+=int(use_model)
                        pending={"mid":obs["mid"],"x":x,"forecast":prediction,"selected":selected,"use_model":use_model}
                        item["selected_forecast_bps"]=selected;item["route"]="ADAPTIVE" if use_model else "PERSISTENCE"
                        item["forecast_bps_next_unique_snapshot"]=prediction
                        item["forecast_sha256"]=digest({"agent":agent,"receipt":receipt,"forecast":prediction,"selected":selected,"weights":w})
                        print("SWARM_PRECOMMIT "+json.dumps({"agent":agent,"forecast_sha256":item["forecast_sha256"]}),flush=True)
                    item["next_interval_seconds"]=interval;item["novelty_ema"]=novelty_ema
                    if q["x-credits-remaining"]<BUDGET-len(rows):raise ValueError("quota reserve insufficient")
                except Exception as e:
                    item["error_type"]=type(e).__name__;item["reason"]=str(e)[:100] if type(e) is ValueError else None
                    if hasattr(e,"code"):item["http"]=e.code
                    stop=item["reason"] or item["error_type"];break
                finally:
                    # <=4 request starts/sec, even with very fast responses.
                    time.sleep(max(0,interval-(time.monotonic()-start)))
            stage["seconds"]=round(time.monotonic()-t0,3);stage["end_utc"]=now()
            stage["metrics"]={"mae_bps":stats(stage.pop("loss")),"persistence_mae_bps":stats(stage.pop("baseline_loss")),"selected_mae_bps":stats(stage.pop("selected_loss")),"mean_interval_seconds":statistics.mean(stage.pop("intervals"))}
            stage["status"]="PASS" if not stop and stage["completed"]==n else "HOLD"
            print("SWARM_STAGE "+json.dumps(stage,separators=(",",":")),flush=True)
            if stop:break
        report["status"]="THREE_STAGE_COMPLETE" if not stop and len(rows)==BUDGET and all(s["status"]=="PASS" for s in report["stages"]) else "HOLD"
    except Exception as e:stop=type(e).__name__
    finally:
        report.update({"stop_reason":stop,"attempted":len(rows),"unique_books":len(seen),"model_updates":steps,"selected_settlements":selected_steps,"final_interval_seconds":interval,"novelty_ema":novelty_ema,"weights":w,"last_quota":last_q,"end_utc":now(),"ledger_sha256":digest(rows),"admission":"HOLD"})
        first=report.get("first_quota_after_request")
        report["account_delta_after_first"]=last_q["x-credits-used"]-first["x-credits-used"] if first and last_q else None
        report["measured_plus_first_tariff_estimate"]=report["account_delta_after_first"]+1 if report["account_delta_after_first"] is not None else None
        Path("swarm-evolution-report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        Path("swarm-evolution-ledger.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
        print("SWARM_REPORT "+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if report["status"]!="THREE_STAGE_COMPLETE":raise SystemExit(2)
if __name__=="__main__":main()
