"""Offline causal replay, no external calls. Same historical observations and
cohort budgets across policies. Cannot demonstrate live sampling improvement."""
import json,copy,math,statistics
from pathlib import Path
from swarm_prime_r35 import agent,init,predict,train
from swarm_key_prime_evolution import digest,prime
from swarm_beatmaker_r37 import BrainWave,pick,control_test,clip
from swarm_tachyon_conductor_r38 import PredictiveConductor,test
EXPECTED="18" # R3.5 source had 18 runs
def obs_rows():
    rows=json.loads(Path("inherited/r35-ledger.json").read_text())
    if len(rows)!=516:raise ValueError("unexpected ledger length")
    groups={}
    for r in rows:
        if r["status"] not in ("OBSERVED","DUPLICATE"):raise ValueError("bad status")
        groups.setdefault(r["run"],[]).append(r)
    if len(groups)!=18:raise ValueError("unexpected run count")
    return groups,rows
def evaluate(groups,policy,theta=True):
    p={i:agent(i) for i in range(1,32)};shared=init(1488);counts={};c=PredictiveConductor();b=c.brain;events=[];losses=[];baseline=[];cold=[];updates=0;novelty_ema=.5;recent=[];run_metrics=[];future=None;future_eval={h:[] for h in (1,2,3)}
    for run,rows in sorted(groups.items()):
        c.begin();future=None;seen=set();remaining=set(p);prev=None;pending=None;rl=[];rb=[];order=[];duration=0
        # common first six chronological runs; same historical identities for warmup.
        warm=run<=6
        if not prime(len(rows)):raise ValueError("nonprime run")
        for r in rows:
            ob=r["observation"];unique=ob["levels_sha256"] not in seen
            # choose before using current observation (only previous state available).
            note=b.note()
            i=r["agent"] if warm else c.choose(p,remaining,counts,note,future,policy=="predictive_adaptive")
            context=(i,min(3,int(future["2"]["entropy"]/3)),note["kind"]) if future else None
            if i not in remaining:raise ValueError("duplicate assignment")
            remaining.remove(i);counts[i]=counts.get(i,0)+1;order.append(i)
            a=p[i];a["observations"]+=1
            a["novelty"]=a.get("novelty",0)+int(unique)
            novelty_ema=.85*novelty_ema+.15*int(unique)
            duration+=note["tick_ms"]
            event={"run":run,"agent":i,"note":note,"warmup":warm,"pre_observation":copy.deepcopy(b.last),"precommitted_future":copy.deepcopy(future),"unique":unique}
            if unique:
                seen.add(ob["levels_sha256"])
                if pending:
                    target=10000*math.log(ob["mid"]/pending["mid"])
                    err=abs(target-pending["prediction"]);base=abs(target);frozen=abs(target-pending["frozen"])
                    pa=p[pending["agent"]];pa["settlements"]+=1;pa["advantage_sum"]+=base-err
                    train(pa["model"],pending["x"],target);train(shared,pending["x"],target);updates+=1
                    b.remember(pending["semi"],clip(.5+(base-err)/2))
                    c.settle(pending["context"],base-err,learn=warm or policy=="predictive_adaptive")
                    recent=(recent+[err])[-12:]
                    if not warm:losses.append(err);baseline.append(base);cold.append(frozen);rl.append(err);rb.append(base)
                move=10000*math.log(ob["mid"]/prev) if prev else 0.
                x=[ob["imbalance"],min(2.,ob["spread_bps"]),clip(move,-2,2),.5]
                personal=predict(a["model"],x)[0];common=predict(shared,x)[0]
                # Same forecast rule in every arm. Only order/identity changes.
                forecast=(personal+common)/2
                pending={"agent":i,"x":x,"mid":ob["mid"],"prediction":forecast,"frozen":(predict(a["frozen"],x)[0]+predict(init(1488),x)[0])/2,"semi":note["semi"],"context":context};prev=ob["mid"]
                event["forecast_sha256"]=digest(pending)
            actual_entropy=12*(1-novelty_ema)
            before={h:len(c.tachyon.errors[h]) for h in (1,2,3)}
            c.tachyon.observe(actual_entropy,learn=warm or policy!="predictive_frozen")
            if not warm:
                for h in (1,2,3):future_eval[h].extend(c.tachyon.errors[h][before[h]:])
            future=c.tachyon.issue()
            # Common warmup reactive music; future2 actually drives next note in predictive arms.
            drive=future["2"]["entropy"] if not warm and policy.startswith("predictive") else actual_entropy
            b.state(entropy=drive,loss=statistics.mean(recent) if recent else 0,fit=10*(novelty_ema-.5),sync=novelty_ema,activity=clip(abs(ob["imbalance"])),attention=clip(a["settlements"]/20),drift=clip(ob["spread_bps"]))
            events.append(event)
        run_metrics.append({"run":run,"n":len(rows),"unique":len(seen),"order":order,"nominal_music_ms":duration,"heldout":not warm,"mae":statistics.mean(rl) if rl else None,"baseline":statistics.mean(rb) if rb else None})
        if run==6:warm_sha=digest({"pool":p,"shared":shared,"conductor":c.snapshot()})
    return {"policy":policy,"theta":theta,"heldout_settlements":len(losses),"mae":statistics.mean(losses),"baseline_mae":statistics.mean(baseline),"frozen_mae":statistics.mean(cold),"updates":updates,"warmup_state_sha256":warm_sha,"run_metrics":run_metrics,"order_sha256":digest([r["order"] for r in run_metrics]),"controller_state":{"step":b.step,"pattern":b.pattern,"theta":b.theta,"energy":b.energy,"tension":b.tension,"mood":b.mood,"memory":b.memory},"events_sha256":digest(events),"tachyon":c.snapshot(),"future_metrics":{str(h):{"n":len(v),"mae":statistics.mean(x["error"] for x in v),"persistence_mae":statistics.mean(x["baseline"] for x in v)} for h,v in future_eval.items()}},events
def main():
    control_test();test();groups,rows=obs_rows();results=[];ledgers={}
    for policy,theta in (("reactive",True),("predictive_frozen",True),("predictive_online",True),("predictive_adaptive",True)):
        r,e=evaluate(groups,policy,theta);results.append(r);ledgers[policy+str(theta)]=e
    assert len({r["warmup_state_sha256"] for r in results})==1
    assert len({r["heldout_settlements"] for r in results})==1
    assert all([x["unique"] for x in r["run_metrics"]]==[x["unique"] for x in results[0]["run_metrics"]] for r in results)
    again,_=evaluate(groups,"predictive_adaptive",True);assert digest(again)==digest(results[3])
    result={"schema":"janus.swarm.r38.tachyon.conductor.replay.v1","status":"REPLAY_COMPLETE","source_run":47947861210,"source_ledger_sha256":digest(rows),"source_rows":len(rows),"warmup_runs":[1,2,3,4,5,6],"heldout_runs":list(range(7,19)),"results":results,"credit_spend":0,"gs_changed":False,"native_admission":"HOLD","limitations":["fixed historical observations: timing/novelty causal effect not identifiable","note timing nominal only: live API rate gate not exercised","models reconstructed from common chronological warmup, not R3.5 final checkpoint","Theta hardware hash component omitted; computational proxy only","same source sequential windows; no external replication"]}
    Path("r38-replay.json").write_text(json.dumps(result,indent=2)+"\n");Path("r38-events.json").write_text(json.dumps(ledgers,indent=2)+"\n")
    print("R38_REPORT "+json.dumps(result,separators=(",",":")),flush=True)
if __name__=="__main__":main()
