"""R3.3 one logical swarm cohort per generation; adaptive prime population.
Single cloud pilot, not an indefinite scheduler. Stop at first novelty regression.
No paid API, retries, trades, additional account, or forecast promotion."""
import os,json,time,math,statistics,copy
from pathlib import Path
from swarm_key_prime_evolution import book,choose,prime,digest,stats,ROUTE
from key_0xarchive_cloud_sensor import query,usage,free,now
PARENT="291d3c4f28cd1736476feae5154feab51f7a6420"
MAX_CREDITS=750
MAX_SECONDS=480
INITIAL={"n":29,"unique":25,"utility":25/29,"weights":[-0.1011880942197325,0.28223886421098765],"interval":0.4798834582050277,"novelty_ema":0.7045535722619982,"generation":0}
# Predecessor's best cohort size, and its end-of-run state (not a cohort-specific checkpoint).
START=37
def decision(n,old,new,best):
    if new<old-1e-12:return "REGRESSION",best
    if abs(new-old)<=1e-12:return "PLATEAU",n
    return "IMPROVEMENT",choose(n,old,new,best)[0]
def test():
    assert prime(START)
    assert decision(37,.8,.7,29)==("REGRESSION",29)
    assert decision(37,.8,.8,29)==("PLATEAU",37)
    assert decision(37,.8,.81,29)==("IMPROVEMENT",41)
    assert decision(37,.7,.8,29)==("IMPROVEMENT",47)
    assert all(prime(decision(37,.7,u,29)[1]) for u in (.6,.7,.71,.75,.8))
def main():
    test()
    report={"schema":"janus.swarm.key.r3.3.single_prime.v1","status":"HOLD","parent_registry_commit":PARENT,"start_utc":now(),"budget_ceiling":MAX_CREDITS,"time_ceiling_seconds":MAX_SECONDS,"policy":"one prime cohort per generation; strictly higher unique-content yield required to replace BEST; first measured decline stops; plateau repeats size; forecast shadow only","initial":INITIAL,"generations":[],"paid_operations":0,"trading_operations":0,"gs_changed":False,"account_scope":"one existing free account","worker_type":"sequential logical agents","admission":"HOLD"}
    rows=[];last_q=None;start=time.monotonic();best=copy.deepcopy(INITIAL);state=copy.deepcopy(INITIAL);n=START;g=0;stop=None
    try:
        if os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("one shot only")
        key=os.environ.get("OXARCHIVE_API_KEY","").strip()
        if not key:raise ValueError("key unavailable")
        while not stop:
            if not prime(n):raise ValueError("nonprime cohort")
            if len(rows)+n>MAX_CREDITS:stop="PILOT_BUDGET_BOUNDARY";break
            if time.monotonic()-start+n*1.25>MAX_SECONDS:stop="PILOT_TIME_BOUNDARY";break
            if last_q and last_q["x-credits-remaining"]<n:stop="PROVIDER_QUOTA_HOLD";break
            g+=1;seen=set();pending=None;loss=[];baseline=[];intervals=[];w=state["weights"][:];interval=state["interval"];ema=state["novelty_ema"];t0=time.monotonic();begin=len(rows)
            gen={"generation":g,"n":n,"start_utc":now(),"prior_best_utility":best["utility"],"inherited_state":copy.deepcopy(state)}
            for i in range(n):
                if time.monotonic()-start>MAX_SECONDS:stop="PILOT_TIME_BOUNDARY";break
                t=time.monotonic();intervals.append(interval);agent=f"SWARM-R33-G{g:03d}-A{i+1:04d}";item={"agent":agent,"generation":g,"reserved_credits":1,"issued_utc":now(),"interval":interval,"status":"UNKNOWN"};rows.append(item)
                try:
                    payload,headers,receipt=query(ROUTE,key);q=usage(headers);item["receipt_sha256"]=receipt;item["quota"]=q
                    if not free(q):raise ValueError("free plan not confirmed")
                    if last_q:
                        delta=q["x-credits-used"]-last_q["x-credits-used"];item["account_used_delta"]=delta
                        if delta!=1 or q["x-credits-limit"]!=last_q["x-credits-limit"]:raise ValueError("account credit delta not isolated one")
                    else:report["first_quota_after_request"]=q
                    last_q=q
                    obs=book(payload);item["observation"]=obs
                    if obs["levels_sha256"] in seen:
                        item["status"]="DUPLICATE_BOOK";ema=.85*ema;interval=min(1.25,interval*1.25)
                    else:
                        seen.add(obs["levels_sha256"]);item["status"]="OBSERVED";ema=.85*ema+.15;interval=max(.25,interval*.94)
                        if pending:
                            y=10000*math.log(obs["mid"]/pending["mid"]);err=y-pending["prediction"];loss.append(abs(err));baseline.append(abs(y));grad=max(-2,min(2,err));w=[max(-3,min(3,a+.01*grad*b)) for a,b in zip(w,pending["features"])]
                        x=[1.,obs["imbalance"]];p=sum(a*b for a,b in zip(w,x));pending={"mid":obs["mid"],"prediction":p,"features":x};item["shadow_forecast_bps"]=p;item["forecast_sha256"]=digest({"agent":agent,"receipt":receipt,"prediction":p,"weights":w});print("R33_PRECOMMIT "+json.dumps({"agent":agent,"sha256":item["forecast_sha256"]}),flush=True)
                    item["next_interval"]=interval
                    if q["x-credits-remaining"]<n-i-1:raise ValueError("quota reserve insufficient")
                except Exception as e:
                    item["error_type"]=type(e).__name__;item["reason"]=str(e)[:100] if type(e) is ValueError else None
                    if hasattr(e,"code"):item["http"]=e.code
                    stop=item["reason"] or item["error_type"];break
                finally:time.sleep(max(0,interval-(time.monotonic()-t)))
            count=len(rows)-begin;u=len(seen)/count if count else 0
            candidate={"n":n,"unique":len(seen),"utility":u,"weights":w,"interval":interval,"novelty_ema":ema,"generation":g}
            gen.update({"attempted":count,"unique":len(seen),"utility":u,"duplicates":sum(x["status"]=="DUPLICATE_BOOK" for x in rows[begin:]),"seconds":round(time.monotonic()-t0,3),"mean_interval":statistics.mean(intervals) if intervals else None,"shadow_mae_bps":stats(loss),"persistence_mae_bps":stats(baseline),"updates":len(loss),"candidate":candidate})
            if stop or count!=n:gen["decision"]="INCOMPLETE_HOLD";stop=stop or "INCOMPLETE"
            else:
                verdict,next_n=decision(n,best["utility"],u,best["n"]);gen["decision"]=verdict;gen["next_n"]=next_n
                if verdict=="REGRESSION":stop="FIRST_NOVELTY_REGRESSION";state=copy.deepcopy(best)
                elif verdict=="IMPROVEMENT":best=copy.deepcopy(candidate);state=copy.deepcopy(candidate);n=next_n
                else:state=copy.deepcopy(best);n=next_n
            report["generations"].append(gen);print("R33_GENERATION "+json.dumps(gen,separators=(",",":")),flush=True)
        report["status"]="REGRESSION_STOP" if stop=="FIRST_NOVELTY_REGRESSION" else "BOUNDARY_HOLD" if stop in ("PILOT_BUDGET_BOUNDARY","PILOT_TIME_BOUNDARY") else "HOLD"
    except Exception as e:stop=type(e).__name__
    finally:
        report.update({"stop_reason":stop,"attempted":len(rows),"last_quota":last_q,"best":best,"rollback_state":best,"best_sha256":digest(best),"ledger_sha256":digest(rows),"end_utc":now()})
        first=report.get("first_quota_after_request")
        report["account_delta_after_first"]=last_q["x-credits-used"]-first["x-credits-used"] if first and last_q else None
        report["measured_plus_first_tariff_estimate"]=report["account_delta_after_first"]+1 if report["account_delta_after_first"] is not None else None
        Path("r33-report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        Path("r33-ledger.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
        print("R33_REPORT "+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if report["status"] not in ("REGRESSION_STOP","BOUNDARY_HOLD"):raise SystemExit(2)
if __name__=="__main__":main()
