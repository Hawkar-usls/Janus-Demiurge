"""R3.4 one prime cohort per run; three matched-start replications per decision.
Single cloud pilot, not an indefinite scheduler. Stop on three-run median regression after matched live reference.
No paid API, retries, trades, additional account, or forecast promotion."""
import os,json,time,math,statistics,copy
from pathlib import Path
from swarm_key_prime_evolution import book,choose,prime,digest,stats,ROUTE
from key_0xarchive_cloud_sensor import query,usage,free,now
PARENT="627a4aebd14a8ff8d3f57fbf68c65ce8160db89f"
MIN_RUNS=3
MAX_CREDITS=750
MAX_SECONDS=480
INITIAL={"n":29,"unique":25,"utility":25/29,"weights":[-0.1011880942197325,0.28223886421098765],"interval":0.4798834582050277,"novelty_ema":0.7045535722619982,"generation":0}
# Predecessor's best cohort size, and its end-of-run state (not a cohort-specific checkpoint).
START=29
def decision(n,old,new,best):
    if new<old-1e-12:return "REGRESSION",best
    if abs(new-old)<=1e-12:return "PLATEAU",n
    return "IMPROVEMENT",choose(n,old,new,best)[0]
def block_verdict(values,ref):
    if len(values)<MIN_RUNS:return "WAIT"
    if len(values)!=MIN_RUNS:raise ValueError("block size")
    return decision(37,ref,statistics.median(values),29)[0]
def test():
    assert prime(START)
    assert statistics.median([.6,.9,.9])==.9
    assert statistics.median([.6,.7,.9])==.7
    assert block_verdict([.6,.9],.8)=="WAIT"
    assert block_verdict([.6,.9,.9],.8)=="IMPROVEMENT"
    assert block_verdict([.6,.7,.9],.8)=="REGRESSION"
    assert block_verdict([.6,.8,.9],.8)=="PLATEAU"
    assert decision(37,.8,.7,29)==("REGRESSION",29)
    assert decision(37,.8,.8,29)==("PLATEAU",37)
    assert decision(37,.8,.81,29)==("IMPROVEMENT",41)
    assert decision(37,.7,.8,29)==("IMPROVEMENT",47)
    assert all(prime(decision(37,.7,u,29)[1]) for u in (.6,.7,.71,.75,.8))
def main():
    test()
    report={"schema":"janus.swarm.key.r3.4.replicated_prime.v1","status":"HOLD","parent_registry_commit":PARENT,"start_utc":now(),"budget_ceiling":MAX_CREDITS,"time_ceiling_seconds":MAX_SECONDS,"policy":"single-cohort runs; at least three complete disjoint time windows with same starting state per decision; calibrate 29 on current market; compare median novelty against matched live reference; stop on block regression; no fixed number of blocks; forecast shadow only","minimum_runs_per_decision":MIN_RUNS,"blocks":[],"initial":INITIAL,"generations":[],"paid_operations":0,"trading_operations":0,"gs_changed":False,"account_scope":"one existing free account","worker_type":"sequential logical agents","admission":"HOLD"}
    rows=[];last_q=None;start=time.monotonic();best=copy.deepcopy(INITIAL);state=copy.deepcopy(INITIAL);n=START;g=0;stop=None;block=[];block_id=1;reference_ready=False;block_start=copy.deepcopy(state)
    try:
        if os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("one shot only")
        key=os.environ.get("OXARCHIVE_API_KEY","").strip()
        if not key:raise ValueError("key unavailable")
        while not stop:
            if not prime(n):raise ValueError("nonprime cohort")
            if len(rows)+n*(MIN_RUNS-len(block))>MAX_CREDITS:stop="PILOT_BUDGET_BOUNDARY";break
            if time.monotonic()-start+n*(MIN_RUNS-len(block))*1.25>MAX_SECONDS:stop="PILOT_TIME_BOUNDARY";break
            if last_q and last_q["x-credits-remaining"]<n*(MIN_RUNS-len(block)):stop="PROVIDER_QUOTA_HOLD";break
            g+=1;state=copy.deepcopy(block_start);seen=set();pending=None;loss=[];baseline=[];intervals=[];w=state["weights"][:];interval=state["interval"];ema=state["novelty_ema"];t0=time.monotonic();begin=len(rows)
            gen={"generation":g,"block":block_id,"replication":len(block)+1,"n":n,"start_utc":now(),"prior_best_utility":best["utility"],"inherited_state":copy.deepcopy(state)}
            for i in range(n):
                if time.monotonic()-start>MAX_SECONDS:stop="PILOT_TIME_BOUNDARY";break
                t=time.monotonic();intervals.append(interval);agent=f"SWARM-R34-G{g:03d}-A{i+1:04d}";item={"agent":agent,"generation":g,"reserved_credits":1,"issued_utc":now(),"interval":interval,"status":"UNKNOWN"};rows.append(item)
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
                        x=[1.,obs["imbalance"]];p=sum(a*b for a,b in zip(w,x));pending={"mid":obs["mid"],"prediction":p,"features":x};item["shadow_forecast_bps"]=p;item["forecast_sha256"]=digest({"agent":agent,"receipt":receipt,"prediction":p,"weights":w});print("R34_PRECOMMIT "+json.dumps({"agent":agent,"sha256":item["forecast_sha256"]}),flush=True)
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
                block.append(copy.deepcopy(candidate))
                gen["decision"]="WAIT_FOR_REPLICATION"
                gen["next_n"]=n
                if len(block)==MIN_RUNS:
                    values=[x["utility"] for x in block];median=statistics.median(values)
                    # Commit the checkpoint of the actual median replication, not a synthetic state.
                    representative=min(block,key=lambda x:(abs(x["utility"]-median),x["generation"]))
                    summary={"block":block_id,"n":n,"runs":[x["generation"] for x in block],"utilities":values,"median_utility":median,"min_utility":min(values),"max_utility":max(values),"median_state":copy.deepcopy(representative),"historical_reference":INITIAL["utility"],"prior_live_best":best["utility"] if reference_ready else None}
                    if not reference_ready:
                        verdict="LIVE_REFERENCE";next_n=37;reference_ready=True;best=copy.deepcopy(representative);state=copy.deepcopy(best)
                    else:
                        verdict=block_verdict(values,best["utility"]);next_n=decision(n,best["utility"],median,best["n"])[1]
                        if verdict=="REGRESSION":stop="REPLICATED_NOVELTY_REGRESSION";state=copy.deepcopy(best)
                        elif verdict=="IMPROVEMENT":best=copy.deepcopy(representative);state=copy.deepcopy(best)
                        else:state=copy.deepcopy(best)
                    summary.update({"decision":verdict,"next_n":next_n,"best_after":copy.deepcopy(best)})
                    report["blocks"].append(summary);print("R34_BLOCK "+json.dumps(summary,separators=(",",":")),flush=True)
                    gen["decision"]=verdict;gen["next_n"]=next_n;n=next_n;block=[];block_id+=1;block_start=copy.deepcopy(state)
            report["generations"].append(gen);print("R34_GENERATION "+json.dumps(gen,separators=(",",":")),flush=True)
        report["status"]="REGRESSION_STOP" if stop=="REPLICATED_NOVELTY_REGRESSION" else "BOUNDARY_HOLD" if stop in ("PILOT_BUDGET_BOUNDARY","PILOT_TIME_BOUNDARY") else "HOLD"
    except Exception as e:stop=type(e).__name__
    finally:
        report.update({"stop_reason":stop,"attempted":len(rows),"last_quota":last_q,"best":best,"rollback_state":best,"best_sha256":digest(best),"ledger_sha256":digest(rows),"end_utc":now()})
        first=report.get("first_quota_after_request")
        report["account_delta_after_first"]=last_q["x-credits-used"]-first["x-credits-used"] if first and last_q else None
        report["measured_plus_first_tariff_estimate"]=report["account_delta_after_first"]+1 if report["account_delta_after_first"] is not None else None
        Path("r34-report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        Path("r34-ledger.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
        print("R34_REPORT "+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if report["status"] not in ("REGRESSION_STOP","BOUNDARY_HOLD"):raise SystemExit(2)
if __name__=="__main__":main()
