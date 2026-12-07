"""R3.6 KONAMI program on live BTC with exact inherited checkpoint. Stable agent identities,
individual neural weights, shared teacher, causal shadow comparisons.
One read-only credit per active agent per run. No native admission."""
import os,time,math,random,json,copy,statistics
from pathlib import Path
from swarm_key_prime_evolution import book,prime,next_prime,choose,digest,ROUTE
from key_0xarchive_cloud_sensor import query,usage,free,now
MAX_CREDITS=1200
MAX_SECONDS=1200
MIN_PAIRS=3
EXPECTED="f74b2dd698c9f082f86d3b0ca478e948a156e40b7b9f758033305701bc025d60"
KONAMI=("UP","UP","DOWN","DOWN","LEFT","RIGHT","LEFT","RIGHT","B","A")
SEED=1488
def previous_prime(n):
    return max((i for i in range(2,n) if prime(i)),default=2)
def init(seed):
    r=random.Random(seed)
    return {"hidden":[[r.uniform(-.2,.2) for _ in range(5)] for _ in range(4)],"out":[r.uniform(-.1,.1) for _ in range(5)],"updates":0}
def predict(m,x):
    z=[math.tanh(sum(a*b for a,b in zip(w,x+[1.]))) for w in m["hidden"]]
    return sum(a*b for a,b in zip(m["out"],z+[1.])),z
def train(m,x,y):
    p,z=predict(m,x);e=max(-2.,min(2.,y-p));out=m["out"][:];lr=.015
    m["out"]=[max(-3.,min(3.,a+lr*e*b)) for a,b in zip(out,z+[1.])]
    for i,w in enumerate(m["hidden"]):
        m["hidden"][i]=[max(-3.,min(3.,a+lr*e*out[i]*(1-z[i]**2)*b)) for a,b in zip(w,x+[1.])]
    m["updates"]+=1
def agent(i):
    m=init(SEED+i)
    return {"id":i,"model":m,"frozen":copy.deepcopy(m),"observations":0,"settlements":0,"advantage_sum":0.,"last_observation":None}
def avg(xs):return statistics.mean(xs) if xs else None
def rank(a):
    # Shrinkage toward zero for agents with little evidence.
    return (a["advantage_sum"]/(a["settlements"]+5),a["settlements"],-a["id"])
def select(pool,active,n):
    if n<=len(active):return sorted(sorted(active,key=lambda i:rank(pool[i]),reverse=True)[:n])
    inactive=sorted(set(pool)-set(active),key=lambda i:rank(pool[i]),reverse=True)
    result=list(active)+inactive[:n-len(active)]
    while len(result)<n:
        i=max(pool,default=0)+1;pool[i]=agent(i);result.append(i)
    return sorted(result)
def test():
    assert previous_prime(29)==23 and next_prime(30)==31
    p={i:agent(i) for i in range(1,30)}
    a=select(p,list(p),23);assert len(a)==23 and len(p)==29
    p[29]["advantage_sum"]=5;p[29]["settlements"]=5
    assert 29 in select(p,list(p),23)
    assert len(select(p,a,29))==29 and len(p)==29
    m=init(1);before=digest(m);train(m,[.1,.2,.3,.4],1.);assert digest(m)!=before and m["updates"]==1
def restore_checkpoint():
    c=json.loads(Path("inherited/r35-checkpoint.json").read_text())
    # Original digest sorted integer agent IDs numerically; restore exact key type.
    c["pool"]={int(k):v for k,v in c["pool"].items()}
    if digest(c)!=EXPECTED:raise ValueError("checkpoint hash mismatch")
    p=c["pool"]
    if set(p)!=set(range(1,32)) or len(c["active"])!=29 or set(p)-set(c["active"])!={5,16}:raise ValueError("identity mismatch")
    if any(p[i]["id"]!=i or p[i]["model"]["updates"]<=0 for i in p):raise ValueError("untrained or mismatched identity")
    if sum(a["model"]["updates"] for a in p.values())!=387 or c["shared"]["updates"]!=387:raise ValueError("update mismatch")
    return c
def main():
    test()
    report={"schema":"janus.swarm.key.r3.6.konami.v1","status":"HOLD","start_utc":now(),"budget_ceiling":MAX_CREDITS,"time_ceiling_seconds":MAX_SECONDS,"min_pairs":MIN_PAIRS,"source":"Hyperliquid BTC 0xArchive live 5-level snapshots","worker_type":"sequential stable logical agents; each has a 25-parameter MLP","forecast_policy":"shadow only; personal, frozen personal, shared, persistence scored on identical next unique observations within run","policy":"KONAMI UP UP DOWN DOWN LEFT RIGHT LEFT RIGHT B A; three runs per observed configuration; B best median novelty; A training-only replay and fresh validation; then bounded FLOW challenge; shadow only","parent_run":47947861210,"parent_checkpoint_sha256":EXPECTED,"commands":[],"restore":"PENDING","gs_changed":False,"native_admission":"HOLD","runs":[],"challenges":[],"paid_operations":0,"trading_operations":0}
    # Fail before API access if checkpoint missing/corrupt.
    c=restore_checkpoint()
    pool=c["pool"];active=c["active"];shared=c["shared"];shared_frozen=c["shared_frozen"];interval=c["interval"]
    report["restore"]="PASS";report["restored_agents"]=len(pool);report["restored_personal_updates"]=sum(a["model"]["updates"] for a in pool.values());report["restored_shared_updates"]=shared["updates"]
    print("R36_RESTORE "+json.dumps({"sha256":digest(c),"pool":len(pool),"active":active,"updates":report["restored_personal_updates"]}),flush=True)
    rows=[];last_q=None;start=time.monotonic();stop=None;run_id=0;key=os.environ.get("OXARCHIVE_API_KEY","").strip();mode="BALANCED";replay=[]
    def collect(ids):
        nonlocal last_q,interval,run_id,stop
        run_id+=1;t0=time.monotonic();seen=set();pending=None;prev=None;begin=len(rows);errs={k:[] for k in ("personal","frozen","shared","shared_frozen","persistence","blend","routed")};updates=0;experienced=0
        # rotate order per run, avoiding permanent first/last agent advantage.
        ordered=ids[run_id%len(ids):]+ids[:run_id%len(ids)]
        for i in ordered:
            if time.monotonic()-start>=MAX_SECONDS:stop="TIME_BOUNDARY";break
            if len(rows)>=MAX_CREDITS:stop="CREDIT_BOUNDARY";break
            a=pool[i];t=time.monotonic();item={"run":run_id,"agent":i,"reserved_credits":1,"issued_utc":now(),"prior_agent_updates":a["model"]["updates"],"status":"UNKNOWN"};rows.append(item)
            try:
                payload,h,receipt=query(ROUTE,key);q=usage(h);item["quota"]=q;item["receipt_sha256"]=receipt
                if not free(q):raise ValueError("free plan unconfirmed")
                if last_q:
                    if q["x-credits-used"]-last_q["x-credits-used"]!=1 or q["x-credits-limit"]!=last_q["x-credits-limit"]:raise ValueError("quota delta not isolated one")
                else:report["first_quota_after_request"]=q
                last_q=q
                ob=book(payload);item["observation"]=ob;a["observations"]+=1;a["last_observation"]=ob["levels_sha256"]
                if ob["levels_sha256"] in seen:
                    item["status"]="DUPLICATE";interval=min(1.25,interval*1.25)
                else:
                    seen.add(ob["levels_sha256"]);item["status"]="OBSERVED";interval=max(.25,interval*.94)
                    if pending:
                        target=10000*math.log(ob["mid"]/pending["mid"])
                        for k,v in pending["forecasts"].items():errs[k].append(abs(target-v))
                        pa=pool[pending["agent"]];pa["settlements"]+=1;pa["advantage_sum"]+=abs(target)-abs(target-pending["forecasts"]["personal"])
                        train(pa["model"],pending["x"],target);train(shared,pending["x"],target);updates+=1
                        replay.append({"agent":pending["agent"],"x":pending["x"],"y":target})
                        item["settled"]={"agent":pending["agent"],"target_bps":target,"forecast_receipt":pending["sha256"]}
                    move=10000*math.log(ob["mid"]/prev) if prev else 0.
                    x=[ob["imbalance"],min(2.,ob["spread_bps"]),max(-2.,min(2.,move)),interval/1.25]
                    forecasts={"personal":predict(a["model"],x)[0],"frozen":predict(a["frozen"],x)[0],"shared":predict(shared,x)[0],"shared_frozen":predict(shared_frozen,x)[0],"persistence":0.}
                    forecasts["blend"]=(forecasts["personal"]+forecasts["shared"])/2
                    forecasts["routed"]={"PERSONAL":forecasts["personal"],"COLLECTIVE":forecasts["shared"],"BALANCED":forecasts["blend"]}[mode]
                    if a["model"]["updates"]:experienced+=1
                    pre={"agent":i,"run":run_id,"receipt":receipt,"forecasts":forecasts,"personal_weights_sha256":digest(a["model"]),"shared_weights_sha256":digest(shared)}
                    item["precommit"]=pre;item["forecast_sha256"]=digest(pre);pending={"agent":i,"x":x,"mid":ob["mid"],"forecasts":forecasts,"sha256":item["forecast_sha256"]};prev=ob["mid"]
                    print("R36_PRECOMMIT "+json.dumps({"run":run_id,"agent":i,"sha256":item["forecast_sha256"]}),flush=True)
                if q["x-credits-remaining"]<len(ordered)-(len(rows)-begin):raise ValueError("quota reserve insufficient")
            except Exception as e:
                item["error_type"]=type(e).__name__;item["reason"]=str(e)[:100] if type(e) is ValueError else None;stop=item["reason"] or item["error_type"];break
            finally:time.sleep(max(0,interval-(time.monotonic()-t)))
        attempted=len(rows)-begin
        out={"run":run_id,"mode":mode,"n":len(ids),"active_ids":ids,"attempted":attempted,"unique":len(seen),"utility":len(seen)/attempted if attempted else None,"complete":not stop and attempted==len(ids),"updates":updates,"experienced_forecasts":experienced,"seconds":round(time.monotonic()-t0,3),"settlements":len(errs["personal"]),"mae_bps":{k:avg(v) for k,v in errs.items()}}
        report["runs"].append(out);print("R36_RUN "+json.dumps(out,separators=(",",":")),flush=True);return out
    def reserve(cost):
        nonlocal stop
        if len(rows)+cost>MAX_CREDITS:stop="CREDIT_BOUNDARY"
        elif time.monotonic()-start+cost*1.25>MAX_SECONDS:stop="TIME_BOUNDARY"
        elif last_q and last_q["x-credits-remaining"]<cost:stop="QUOTA_HOLD"
        return not stop
    def measure(label,ids):
        if not reserve(len(ids)*MIN_PAIRS):return None
        batch=[]
        for _ in range(MIN_PAIRS):
            r=collect(ids)
            if not r["complete"]:return None
            batch.append(r)
        u=statistics.median(r["utility"] for r in batch)
        count=sum(r["settlements"] for r in batch)
        loss=sum(r["mae_bps"]["routed"]*r["settlements"] for r in batch if r["settlements"])/count if count else None
        baseline=sum(r["mae_bps"]["persistence"]*r["settlements"] for r in batch if r["settlements"])/count if count else None
        out={"command":label,"n":len(ids),"active_ids":ids[:],"mode":mode,"runs":[r["run"] for r in batch],"median_utility":u,"routed_mae_bps":loss,"baseline_mae_bps":baseline,"settlements":count}
        report["commands"].append(out);print("R36_COMMAND "+json.dumps(out,separators=(",",":")),flush=True)
        return out
    try:
        if os.environ.get("GITHUB_RUN_ATTEMPT")!="1" or not key:raise ValueError("run/key unavailable")
        measured=[];initial=measure("INITIAL",active)
        if initial:measured.append(initial)
        for cmd in KONAMI:
            if stop:break
            if cmd=="UP":active=select(pool,active,next_prime(len(active)+1))
            elif cmd=="DOWN":active=select(pool,active,previous_prime(len(active)))
            elif cmd=="LEFT":mode="PERSONAL"
            elif cmd=="RIGHT":mode="COLLECTIVE"
            elif cmd=="B":
                # Select composition from completed blocks, preserve later learning for all IDs.
                best=max(measured,key=lambda r:(r["median_utility"],-(r["routed_mae_bps"] if r["routed_mae_bps"] is not None else math.inf),-r["n"]))
                active=best["active_ids"][:];mode=best["mode"]
                b={"command":"B","selected_from":best["command"],"n":len(active),"active_ids":active[:],"mode":mode,"median_utility":best["median_utility"],"policy":"best novelty, then routed loss; latest weights retained; not native admission"}
                report["commands"].append(b);print("R36_COMMAND "+json.dumps(b,separators=(",",":")),flush=True);continue
            elif cmd=="A":
                # Consolidate only past settled labels, once. No future data or extra API calls.
                before=digest(shared)
                for ex in replay:train(shared,ex["x"],ex["y"])
                report["consolidation"]={"samples":len(replay),"before":before,"after":digest(shared),"only_shared_replay":True}
            x=measure(cmd,active)
            if x is None:break
            measured.append(x)
        report["konami_complete"]=not stop and [x["command"] for x in report["commands"]]==["INITIAL"]+list(KONAMI)
        if report["konami_complete"]:
            # Return control to FLOW: compare one lower prime against current, in alternating pairs.
            target=previous_prime(len(active));cost=MIN_PAIRS*(len(active)+target)
            if target<len(active) and reserve(cost):
                candidate=select(pool,active,target);pairs=[]
                for j in range(MIN_PAIRS):
                    if j%2==0:r=collect(active);z=collect(candidate) if not stop else None
                    else:z=collect(candidate);r=collect(active) if not stop else None
                    if stop or not r or not z or not r["complete"] or not z["complete"]:break
                    pairs.append({"reference_run":r["run"],"candidate_run":z["run"],"difference":z["utility"]-r["utility"]})
                if len(pairs)==MIN_PAIRS:
                    delta=statistics.median(x["difference"] for x in pairs)
                    verdict="ACCEPT_NOVELTY" if delta>0 and sum(x["difference"]>0 for x in pairs)>=2 else "RETAIN"
                    if verdict=="ACCEPT_NOVELTY":active=candidate
                    report["challenges"].append({"direction":"DOWN","candidate_n":target,"pairs":pairs,"median_difference":delta,"decision":verdict,"active_n":len(active)})
                    stop="FLOW_CHALLENGE_COMPLETE"
            elif not stop:stop="FLOW_NO_LOWER_PRIME"
        report["status"]="KONAMI_COMPLETE" if report["konami_complete"] and stop in ("FLOW_CHALLENGE_COMPLETE","CREDIT_BOUNDARY","TIME_BOUNDARY","FLOW_NO_LOWER_PRIME") else "HOLD"
    except Exception as e:stop=type(e).__name__
    finally:
        checkpoint={"active":active,"pool":pool,"shared":shared,"shared_frozen":shared_frozen,"interval":interval}
        report.update({"stop_reason":stop,"attempted":len(rows),"last_quota":last_q,"end_utc":now(),"active_n":len(active),"pool_n":len(pool),"trained_agents":sum(a["model"]["updates"]>0 for a in pool.values()),"personal_updates":sum(a["model"]["updates"] for a in pool.values()),"shared_updates":shared["updates"],"checkpoint_sha256":digest(checkpoint),"ledger_sha256":digest(rows),"initial_agent_weights":"exact R3.5 inherited checkpoint; additional agents seeded only when reserve exhausted"})
        first=report.get("first_quota_after_request")
        report["account_delta_after_first"]=last_q["x-credits-used"]-first["x-credits-used"] if first and last_q else None
        report["estimated_total_credits"]=report["account_delta_after_first"]+1 if report["account_delta_after_first"] is not None else None
        for name,obj in (("report",report),("ledger",rows),("checkpoint",checkpoint)):Path("r36-"+name+".json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
        print("R36_REPORT "+json.dumps(report,separators=(",",":"),allow_nan=False),flush=True)
    if report["status"]!="KONAMI_COMPLETE":raise SystemExit(2)
if __name__=="__main__":main()
