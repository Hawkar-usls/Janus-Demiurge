"""Live predictive conductor, R3.9. One existing free credit per request.
Compare causal policies on alternating live windows, not identical counterfactual data.
Keep all agent identities; only eligible roster/order/pace change."""
import os,time,math,json,copy,statistics
from pathlib import Path
from swarm_prime_r35 import agent,init,predict,train,previous_prime
from swarm_key_prime_evolution import book,prime,next_prime,digest,ROUTE
from swarm_tachyon_conductor_r38 import PredictiveConductor
from swarm_beatmaker_r37 import pick,clip
from key_0xarchive_cloud_sensor import query,usage,free,now
MAX_CREDITS=750
MAX_SECONDS=600
MIN_PAIRS=3
EXPECTED="7812cef6ffffd59274f7e19b5752c0c06cb5137a6ef43922bfff4a72d288487d"
REPLAY_SHA="d89b5cf5cb35e49a139892b02456048dcab4133acaf7706091c90eda269c297a"
def restore():
    d=json.loads(Path("konami/r36-checkpoint.json").read_text())
    d["pool"]={int(k):v for k,v in d["pool"].items()}
    if digest(d)!=EXPECTED or len(d["pool"])!=37 or len(d["active"])!=23:raise ValueError("R36 checkpoint mismatch")
    if sum(a["model"]["updates"] for a in d["pool"].values())!=1182 or d["shared"]["updates"]!=1796:raise ValueError("training mismatch")
    r=json.loads(Path("tachyon/r38-replay.json").read_text())
    if r["source_ledger_sha256"]!=REPLAY_SHA:raise ValueError("R38 provenance mismatch")
    x=next(a for a in r["results"] if a["policy"]=="predictive_online")["tachyon"]
    c=PredictiveConductor()
    for k in ("weights","updates","confidence","lr"):
        setattr(c.tachyon,"w" if k=="weights" else k,{int(h):v for h,v in x[k].items()})
    if sum(c.tachyon.updates.values())!=1440:raise ValueError("Tachyon updates mismatch")
    # R38 snapshot lacks full musical phase/EMA; restore memory and reset phase explicitly.
    c.brain.memory={int(k):tuple(v) for k,v in x["brain"]["memory"].items()}
    c.brain.theta=x["brain"]["theta"]
    c.credit={tuple(k):tuple(v) for k,v in x["credit"]};c.credit_updates=x["credit_updates"]
    return d,c
def test():
    d,c=restore()
    assert all(a["model"]["updates"]>0 for a in d["pool"].values())
    assert previous_prime(23)==19 and next_prime(24)==29
    assert c.tachyon.updates[2]==480
    print("R39_RESTORE_PASS",flush=True)
def main():
    d,c=restore();pool=d["pool"];shared=d["shared"];active=d["active"][:]
    key=os.environ.get("OXARCHIVE_API_KEY","").strip()
    report={"schema":"janus.swarm.r39.live.predictive.orchestration.v1","status":"HOLD","start_utc":now(),"parent_checkpoint":EXPECTED,"parent_tachyon_source":REPLAY_SHA,"restore":"PASS","restored_agent_updates":1182,"restored_shared_updates":1796,"restored_tachyon_updates":1440,"music_restore":"phrase memory and theta restored; phase and smoothed music state reset","credit_limit":MAX_CREDITS,"time_limit":MAX_SECONDS,"runs":[],"challenges":[],"gs_changed":False,"native_admission":"HOLD"}
    rows=[];counts={};last_q=None;start=time.monotonic();stop=None;run_no=0;interval=d["interval"];ema=.75;recent=[];mode="REACTIVE";n=len(active)
    def reserve(cost):
        nonlocal stop
        if len(rows)+cost>MAX_CREDITS:stop="CREDIT_BOUNDARY"
        elif time.monotonic()-start+cost*1.25>MAX_SECONDS:stop="TIME_BOUNDARY"
        elif last_q and last_q["x-credits-remaining"]<cost:stop="QUOTA_HOLD"
        return not stop
    def collect(n,policy):
        nonlocal last_q,interval,ema,stop,run_no
        run_no+=1;start_run=time.monotonic();seen=set();eligible=set(pool);used=[];pending=None;future=None;prev=None;loss=[];base=[];begin=len(rows);c.begin()
        for j in range(n):
            if time.monotonic()-start>=MAX_SECONDS:stop="TIME_BOUNDARY";break
            # BEFORE provider request: use only settled state and precommitted future2.
            note=c.brain.note()
            i=pick(pool,eligible,note,j,counts,"beatmaker")
            eligible.remove(i);used.append(i);counts[i]=counts.get(i,0)+1
            # Both arms same bounded pace mapping; only input to music differs.
            delay=clip(.65*interval+.35*(note["tick_ms"]/122)*.75,.25,1.25)
            pre={"run":run_no,"slot":j,"agent":i,"policy":policy,"note":note,"forecast":copy.deepcopy(future),"delay":delay,"pre_state":copy.deepcopy(c.brain.last)}
            receipt_hash=digest(pre);item={"decision":pre,"decision_sha256":receipt_hash,"status":"UNKNOWN"};rows.append(item)
            print("R39_ACTION "+json.dumps({"run":run_no,"slot":j,"agent":i,"policy":policy,"sha256":receipt_hash}),flush=True)
            t=time.monotonic()
            try:
                payload,h,receipt=query(ROUTE,key);q=usage(h);item.update({"receipt_sha256":receipt,"quota":q})
                if not free(q):raise ValueError("free plan unconfirmed")
                if last_q and (q["x-credits-used"]-last_q["x-credits-used"]!=1 or q["x-credits-limit"]!=last_q["x-credits-limit"]):raise ValueError("quota delta not isolated one")
                if last_q is None:report["first_quota_after_request"]=q
                last_q=q
                ob=book(payload);item["observation"]=ob;a=pool[i];a["observations"]+=1
                unique=ob["levels_sha256"] not in seen;a["novelty"]=a.get("novelty",0)+int(unique)
                a["last_observation"]=ob["levels_sha256"];ema=.85*ema+.15*int(unique)
                interval=clip(interval*(.94 if unique else 1.25),.25,1.25)
                item["status"]="OBSERVED" if unique else "DUPLICATE"
                if unique:
                    seen.add(ob["levels_sha256"])
                    if pending:
                        y=10000*math.log(ob["mid"]/pending["mid"]);e=abs(y-pending["p"]);bl=abs(y);loss.append(e);base.append(bl)
                        pa=pool[pending["i"]];pa["settlements"]+=1;pa["advantage_sum"]+=bl-e
                        train(pa["model"],pending["x"],y);train(shared,pending["x"],y)
                        c.brain.remember(pending["semi"],clip(.5+(bl-e)/2));recent.append(e);del recent[:-12]
                    x=[ob["imbalance"],min(2.,ob["spread_bps"]),clip(10000*math.log(ob["mid"]/prev),-2,2) if prev else 0.,interval/1.25]
                    p=(predict(a["model"],x)[0]+predict(shared,x)[0])/2
                    pending={"i":i,"x":x,"mid":ob["mid"],"p":p,"semi":note["semi"]};prev=ob["mid"];item["shadow_forecast_sha256"]=digest(pending)
                entropy=12*(1-ema);c.tachyon.observe(entropy);future=c.tachyon.issue()
                drive=future["2"]["entropy"] if policy=="PREDICTIVE" else entropy
                c.brain.state(entropy=drive,loss=statistics.mean(recent) if recent else 0.,fit=10*(ema-.5),sync=ema,activity=abs(ob["imbalance"]),attention=clip(a["settlements"]/20),drift=clip(ob["spread_bps"]))
                if q["x-credits-remaining"]<n-j-1:raise ValueError("quota reserve insufficient")
            except Exception as e:
                item["error_type"]=type(e).__name__;stop=str(e)[:100] if type(e) is ValueError else type(e).__name__;break
            finally:time.sleep(max(0,delay-(time.monotonic()-t)))
        count=len(rows)-begin;u=len(seen)/count if count else 0
        r={"run":run_no,"policy":policy,"n":n,"ids":used,"attempted":count,"unique":len(seen),"utility":u,"seconds":round(time.monotonic()-start_run,3),"mae_bps":statistics.mean(loss) if loss else None,"baseline_mae_bps":statistics.mean(base) if base else None,"settlements":len(loss),"complete":not stop and count==n}
        report["runs"].append(r);print("R39_RUN "+json.dumps(r,separators=(",",":")),flush=True);return r
    def challenge(ref_n,ref_mode,cand_n,cand_mode):
        nonlocal active
        if not reserve(MIN_PAIRS*(ref_n+cand_n)):return None
        pairs=[];candidate=None
        for j in range(MIN_PAIRS):
            if j%2==0:r=collect(ref_n,ref_mode);z=collect(cand_n,cand_mode) if not stop else None
            else:z=collect(cand_n,cand_mode);r=collect(ref_n,ref_mode) if not stop else None
            if stop or not r or not z or not r["complete"] or not z["complete"]:return None
            pairs.append({"ref_run":r["run"],"candidate_run":z["run"],"novelty_difference":z["utility"]-r["utility"],"unique_per_second_difference":z["unique"]/z["seconds"]-r["unique"]/r["seconds"]})
            candidate=z
        delta=statistics.median(p["novelty_difference"] for p in pairs)
        wins=sum(p["novelty_difference"]>0 for p in pairs)
        verdict="ACCEPT_NOVELTY" if delta>0 and wins>=2 else "RETAIN"
        if verdict=="ACCEPT_NOVELTY":active=candidate["ids"][:]
        x={"reference_n":ref_n,"reference_policy":ref_mode,"candidate_n":cand_n,"candidate_policy":cand_mode,"pairs":pairs,"median_delta":delta,"wins":wins,"decision":verdict}
        report["challenges"].append(x);print("R39_CHALLENGE "+json.dumps(x,separators=(",",":")),flush=True);return x
    try:
        if os.environ.get("GITHUB_RUN_ATTEMPT")!="1" or not key:raise ValueError("run/key unavailable")
        z=challenge(n,"REACTIVE",n,"PREDICTIVE")
        if z and z["decision"]=="ACCEPT_NOVELTY":mode="PREDICTIVE"
        # Probe both adjacent prime sizes; continue until both directions rejected or resource boundary.
        direction="DOWN";rejected=set()
        while not stop and z:
            target=previous_prime(n) if direction=="DOWN" else next_prime(n+1)
            if target==n or target>len(pool):
                rejected.add(direction)
            else:
                z=challenge(n,mode,target,mode)
                if not z:break
                if z["decision"]=="ACCEPT_NOVELTY":n=target;rejected=set()
                else:rejected.add(direction)
            if len(rejected)==2:stop="BOTH_DIRECTIONS_REJECTED";break
            direction="UP" if direction=="DOWN" else "DOWN"
        report["status"]="PILOT_COMPLETE" if report["challenges"] and stop in ("BOTH_DIRECTIONS_REJECTED","CREDIT_BOUNDARY","TIME_BOUNDARY") else "HOLD"
    except Exception as e:stop=type(e).__name__
    finally:
        ck={"pool":pool,"active":active,"shared":shared,"shared_frozen":d["shared_frozen"],"interval":interval,"conductor":c.snapshot()}
        report.update({"stop":stop,"attempted":len(rows),"last_quota":last_q,"end_utc":now(),"selected_policy":mode,"selected_n":n,"retained_agent_ids":active,"pool_n":len(pool),"personal_updates":sum(a["model"]["updates"] for a in pool.values()),"shared_updates":shared["updates"],"tachyon_updates":c.tachyon.updates,"forecast_metrics":{str(h):{"n":len(v),"mae":statistics.mean(x["error"] for x in v) if v else None,"persistence_mae":statistics.mean(x["baseline"] for x in v) if v else None} for h,v in c.tachyon.errors.items()},"checkpoint_sha256":digest(ck),"ledger_sha256":digest(rows)})
        for name,obj in (("report",report),("ledger",rows),("checkpoint",ck)):Path("r39-"+name+".json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
        print("R39_REPORT "+json.dumps(report,separators=(",",":")),flush=True)
    if report["status"]!="PILOT_COMPLETE":raise SystemExit(2)
if __name__=="__main__":main()
