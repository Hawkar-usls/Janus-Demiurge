"""R3.9.2 causal replay. Same historical rows, same earlier weights, no API calls.
Full metric score is a local telemetry prototype, not whole-organ live federation."""
import copy,hashlib,json,math,statistics,sys,random
from pathlib import Path
from swarm_live_r391 import restore
from swarm_key_prime_evolution import digest
from swarm_prime_r35 import predict,train
from swarm_beatmaker_r37 import pick,clip
from ego_r392_pinned_critic import review
LEDGER="a2d5365db05676cb69618c7a8fa23dedeaff36048258f3a87a0201c0ec7622dd"
CHECKPOINT="29d5e86c122aa4e74470b3eff428f7d80f65573d017a453ff01e7cd4ad1caf52"
TARGET="efc39a7dd71ba2cd89da0f61dbfc245c0ebb9258"
ARMS=("SEQUENTIAL","REACTIVE","PREDICTIVE_R391","FULL_SCORE_R392")
WARM=12
SPEC=json.loads(Path("tools/r392-full-score-spec.json").read_text())
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)
def sha(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def portable(x):
    if isinstance(x,dict):return {str(k):portable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [portable(v) for v in x]
    return x
def load():
    r=json.loads(Path("source/r391-report.json").read_text());rows=json.loads(Path("source/r391-ledger.json").read_text())
    assert digest(rows)==r["ledger_sha256"]==LEDGER and len(rows)==1290
    ck=json.loads(Path("source/r391-checkpoint.json").read_text());ck["pool"]={int(k):v for k,v in ck["pool"].items()}
    for k in ("weights","updates","confidence","lr"):ck["conductor"][k]={int(h):v for h,v in ck["conductor"][k].items()}
    ck["conductor"]["brain"]["memory"]={int(k):v for k,v in ck["conductor"]["brain"]["memory"].items()}
    assert digest(ck)==r["checkpoint_sha256"]==CHECKPOINT
    groups={}
    for row in rows:
        assert digest(row["decision"])==row["decision_sha256"] and row["status"] in ("OBSERVED","DUPLICATE")
        groups.setdefault(row["decision"]["run"],[]).append(row)
    assert list(groups)==list(range(1,49))
    assert all(len(g)==r["runs"][i-1]["n"] for i,g in groups.items())
    return r,groups
# Frozen operational rule set, not a learned or independent scientific EGO verdict.
# The same rule is used for all arms, and uses only realized outcomes.
def critic_flags(mae,base,f2,fb2,novelty):
    return [int(mae>base),int(f2>fb2),int(novelty<.75)]
def preaudit():
    r,g=load();n=sum(x["settlements"] for x in r["runs"])
    m=sum(x["mae_bps"]*x["settlements"] for x in r["runs"])/n
    b=sum(x["baseline_mae_bps"]*x["settlements"] for x in r["runs"])/n
    f=r["forecast_metrics"]["2"]
    u=sum(x["unique"] for x in r["runs"])/r["attempted"]
    result={"schema":"janus.ego.r392.preexam.v1","target":TARGET,"source_ledger":LEDGER,"checkpoint":CHECKPOINT,"integrity":"PASS","critic_rules":["PRICE_MAE_GT_PERSISTENCE","F2_MAE_GT_PERSISTENCE","NOVELTY_LT_075"],"flags":critic_flags(m,b,f["mae"],f["persistence_mae"],u),"price_mae":m,"price_baseline":b,"f2_mae":f["mae"],"f2_baseline":f["persistence_mae"],"novelty":u,"review":review(TARGET,{"CONTINUAL_LEARNING":{"verdict":"PASS","receipt_sha256":CHECKPOINT,"change_sha":TARGET},"SCIENTIFIC_FALSIFICATION":{"verdict":"FAIL","receipt_sha256":LEDGER,"change_sha":TARGET}}),"independence":"SAME_SYSTEM_SHADOW","native_admission":"HOLD","market_credits":0}
    result["sha256"]=sha(result);Path("ego-preexam.json").write_text(json.dumps(result,indent=2)+"\n")
    print("EGO_R392_PRE "+canonical(result),flush=True)
def flat(obj,prefix=""):
    if isinstance(obj,dict):
        for k,v in sorted(obj.items(),key=lambda x:str(x[0])):yield from flat(v,prefix+"."+str(k))
    elif isinstance(obj,(list,tuple)):
        for i,v in enumerate(obj):yield from flat(v,prefix+"."+str(i))
    elif isinstance(obj,(int,float)) and math.isfinite(obj):yield prefix,float(obj)
def norm(v):return math.copysign(math.log1p(abs(v))/ (1+math.log1p(abs(v))),v)
def vec(frame,n=32):
    xs=[0.]*n;counts=[0]*n
    for k,v in flat(frame):
        h=hashlib.sha256(k.encode()).digest();i=int.from_bytes(h[:4],"big")%n
        xs[i]+=(1 if h[4]&1 else -1)*norm(v);counts[i]+=1
    return [xs[i]/max(1,counts[i]) for i in range(n)]
def music(frame):
    # Explicit per-metric note mapping with raw value preserved in frame.
    return {k:{"pitch":int(round(6+6*norm(v))),"velocity":int(32+95*abs(norm(v)))} for k,v in flat(frame)}
def dot(w,x):return sum(a*b for a,b in zip(w,x))
def sigmoid(z):return 1/(1+math.exp(-clip(z,-20,20)))
def mean(x):return statistics.mean(x) if x else 0.
def full_frame(pool,c,counts,prior,ema,interval,recent,future,ego,last_flags,n,j,run):
    # Only previous observed provider data; historical action IDs and forecasts excluded.
    # Numerical model parameters are checkpoint state, not telemetry measurements.
    raw={"SWARM":{"pool":len(pool),"active_sample_count":n,"reserve":len(pool)-n,"slot":j,"agents":{str(i):{"settlements":a["settlements"],"observations":a["observations"],"novelty":a.get("novelty",0),"advantage_sum":a["advantage_sum"],"model_updates":a["model"]["updates"],"activation_count":counts.get(i,0)} for i,a in pool.items()}},"TACHYON":{"future":future,"confidence":c.tachyon.confidence,"updates":c.tachyon.updates,"lr":c.tachyon.lr,"recent_error":{str(h):mean([x["error"] for x in v[-32:]]) if v else None for h,v in c.tachyon.errors.items()},"recent_baseline":{str(h):mean([x["baseline"] for x in v[-32:]]) if v else None for h,v in c.tachyon.errors.items()}},"BEATMAKER":portable(vars(c.brain)),"KEY":{"quota":prior.get("quota"),"accounting":prior.get("accounting"),"historical_not_live":True},"BEACON":{"observation":prior.get("observation"),"receipt_sha256":prior.get("receipt_sha256"),"status":prior.get("status"),"novelty_ema":ema},"FLOW":{"interval":interval},"AUTODIDACT":{"settled_loss":recent},"EGO":{"forecast":ego,"previous_rule_flags":last_flags},"CHRONOS":{"historical_run":run,"slot":j}}
    # Explicit unknown for non-connected organ lanes, never fake zero.
    for track in SPEC["tracks"]:raw.setdefault(track["organ"],{"status":"UNKNOWN"})
    return portable(raw)
def checkpoint(pool,shared,c,counts,interval,ema,recent,w,ego_w,last_flags,run,slot,pending,seen,future,prior,prev):
    return portable({"pool":pool,"shared":shared,"brain":vars(c.brain),"tachyon":vars(c.tachyon),"credit":c.snapshot()["credit"],"credit_updates":c.credit_updates,"counts":counts,"interval":interval,"ema":ema,"recent":recent,"score_weights":w,"ego_weights":ego_w,"last_flags":last_flags,"run":run,"slot":slot,"pending":pending,"seen":sorted(seen),"future":future,"prior":prior,"prev":prev})
def evaluate(groups,arm,save=False):
    d,c,_=restore();pool=d["pool"];shared=d["shared"];counts={};interval=d["interval"];ema=.75;recent=[];prior={};future=None
    w={i:[0.]*35 for i in pool};ew=[[0.]*33 for _ in range(3)];last_flags=None
    run_stats=[];events=[];checkpoints=[];warm_hash=None
    for run,rows in groups.items():
        warm=run<=WARM;mode="PREDICTIVE_R391" if warm else arm
        c.begin();future=None;seen=set();eligible=set(pool);pending=None;prev=None;loss=[];base=[];order=[];n=len(rows)
        ef=[1.]+vec(full_frame(pool,c,counts,prior,ema,interval,recent,None,None,last_flags,n,0,run))
        ep=[sigmoid(dot(v,ef)) for v in ew];eb=[float(x) for x in last_flags] if last_flags is not None else [.5]*3
        epre={"run":run,"forecast":ep,"persistence":eb,"past_state_sha256":sha(ef)}
        # Committed before accessing this window's outcomes.
        print("R392_EGO_FORECAST "+canonical({"arm":arm,"warm":warm,**epre,"sha256":sha(epre)}),flush=True)
        before={h:len(c.tachyon.errors[h]) for h in (1,2,3)}
        for j,row in enumerate(rows):
            note=c.brain.note()
            frame=full_frame(pool,c,counts,prior,ema,interval,recent,future,ep,last_flags,n,j,run)
            tones=music(frame)
            xv=vec(frame)
            def af(i):
                a=pool[i];pitch=(i-1)%12;target=note["semi"]%12;dist=min((pitch-target)%12,(target-pitch)%12)
                return [1.]+xv+[norm(a["advantage_sum"]/(a["settlements"]+5)),1-dist/6]
            if mode=="SEQUENTIAL":i=min(eligible)
            elif mode=="FULL_SCORE_R392":
                # Learned expected price advantage plus stable pitch/experience prior.
                i=max(eligible,key=lambda k:(dot(w[k],af(k))+.10*af(k)[-1]+.10*af(k)[-2]+.04/math.sqrt(1+counts.get(k,0)),-k))
            else:i=pick(pool,eligible,note,j,counts,"beatmaker")
            action=af(i);eligible.remove(i);order.append(i);counts[i]=counts.get(i,0)+1
            pre={"run":run,"slot":j,"agent":i,"mode":mode,"note":note,"future":future,"score_sha256":sha(tones),"metrics_sha256":sha(frame),"ego_forecast_sha256":sha(epre),"predicted_advantage":dot(w[i],action)}
            prehash=sha(portable(pre))
            # Only now access current historical observation.
            ob=row["observation"];a=pool[i];a["observations"]+=1
            unique=ob["levels_sha256"] not in seen;a["novelty"]=a.get("novelty",0)+int(unique);a["last_observation"]=ob["levels_sha256"]
            ema=.85*ema+.15*int(unique);interval=clip(interval*(.94 if unique else 1.25),.25,1.25)
            if unique:
                seen.add(ob["levels_sha256"])
                if pending:
                    y=10000*math.log(ob["mid"]/pending["mid"]);e=abs(y-pending["p"]);bl=abs(y)
                    loss.append(e);base.append(bl);pa=pool[pending["i"]];pa["settlements"]+=1;pa["advantage_sum"]+=bl-e
                    train(pa["model"],pending["x"],y);train(shared,pending["x"],y)
                    c.brain.remember(pending["semi"],clip(.5+(bl-e)/2));recent=(recent+[e])[-12:]
                    k=pending["i"];feat=pending["action"];err=clip(bl-e-dot(w[k],feat),-1,1)
                    if warm or mode=="FULL_SCORE_R392":w[k]=[clip(v+.025*err*z,-2,2) for v,z in zip(w[k],feat)]
                x=[ob["imbalance"],min(2.,ob["spread_bps"]),clip(10000*math.log(ob["mid"]/prev),-2,2) if prev else 0.,interval/1.25]
                pending={"i":i,"x":x,"p":(predict(a["model"],x)[0]+predict(shared,x)[0])/2,"mid":ob["mid"],"semi":note["semi"],"action":action};prev=ob["mid"]
            entropy=12*(1-ema);c.tachyon.observe(entropy);future=c.tachyon.issue()
            drive=entropy
            if mode=="PREDICTIVE_R391":drive=future["2"]["entropy"]
            elif mode=="FULL_SCORE_R392":
                # Causal F2 gate; only settled historical errors; fall back to persistence.
                tail=c.tachyon.errors[2][-32:];trust=clip(1-mean([t["error"] for t in tail])/(mean([t["baseline"] for t in tail])+1e-9)) if len(tail)>=16 else 0.
                drive=entropy+trust*(future["2"]["entropy"]-entropy)
            c.brain.state(entropy=drive,loss=mean(recent),fit=10*(ema-.5),sync=ema,activity=abs(ob["imbalance"]),attention=clip(a["settlements"]/20),drift=clip(ob["spread_bps"]))
            prior={k:row[k] for k in ("observation","quota","accounting","receipt_sha256","status")}
            if save:events.append({"pre":portable(pre),"pre_sha256":prehash,"metrics":frame,"score":tones,"outcome":{"unique":unique,"source_receipt":row["receipt_sha256"]}})
            if save and (j%16==15 or j==n-1):
                state=checkpoint(pool,shared,c,counts,interval,ema,recent,w,ew,last_flags,run,j,pending,seen,future,prior,prev)
                # Full serializable phrase state, not a claim of durable upload mid-run.
                checkpoints.append({"sha256":sha(state),"state":state})
        fm={str(h):{"n":len(v),"mae":mean([t["error"] for t in v]),"baseline":mean([t["baseline"] for t in v])} for h in (1,2,3) for v in [c.tachyon.errors[h][before[h]:]]}
        actual=critic_flags(mean(loss),mean(base),fm["2"]["mae"],fm["2"]["baseline"],len(seen)/n)
        # Strictly settle after evaluation; prior predictions immutable.
        run_stats.append({"run":run,"warm":warm,"n":n,"unique":len(seen),"settlements":len(loss),"mae":mean(loss),"baseline":mean(base),"future":fm,"order":order,"ego":{"precommit":epre,"sha256":sha(epre),"actual_rule_flags":actual,"brier":mean([(p-y)**2 for p,y in zip(ep,actual)]),"persistence_brier":mean([(p-y)**2 for p,y in zip(eb,actual)])}})
        for k,y in enumerate(actual):ew[k]=[clip(v+.08*(y-ep[k])*z,-5,5) for v,z in zip(ew[k],ef)]
        last_flags=actual
        if run==WARM:warm_hash=sha(checkpoint(pool,shared,c,counts,interval,ema,recent,w,ew,last_flags,run,n-1,pending,seen,future,prior,prev))
    held=run_stats[WARM:];n=sum(x["settlements"] for x in held)
    state=checkpoint(pool,shared,c,counts,interval,ema,recent,w,ew,last_flags,run,len(rows)-1,pending,seen,future,prior,prev)
    out={"arm":arm,"warm_sha256":warm_hash,"heldout_rows":sum(x["n"] for x in held),"heldout_settlements":n,"price_mae":sum(x["mae"]*x["settlements"] for x in held)/n,"price_baseline":sum(x["baseline"]*x["settlements"] for x in held)/n,"ego_brier":mean([x["ego"]["brier"] for x in held]),"ego_persistence_brier":mean([x["ego"]["persistence_brier"] for x in held]),"ego_predictions":len(held)*3,"forecast_metrics":{str(h):{"n":sum(x["future"][str(h)]["n"] for x in held),"mae":sum(x["future"][str(h)]["mae"]*x["future"][str(h)]["n"] for x in held)/sum(x["future"][str(h)]["n"] for x in held),"baseline":sum(x["future"][str(h)]["baseline"]*x["future"][str(h)]["n"] for x in held)/sum(x["future"][str(h)]["n"] for x in held)} for h in (1,2,3)},"runs":run_stats,"state_sha256":sha(state)}
    if save:
        Path("r392-score-events.json").write_text(canonical(events)+"\n")
        Path("r392-phrase-checkpoints.json").write_text(canonical(checkpoints)+"\n")
        Path("r392-candidate.json").write_text(canonical(state)+"\n")
        assert all(sha(x["state"])==x["sha256"] for x in json.loads(Path("r392-phrase-checkpoints.json").read_text()))
        out["phrase_checkpoint_count"]=len(checkpoints);out["score_events"]=len(events)
    return out
def main():
    r,groups=load()
    pre=json.loads(Path("preaudit/ego-preexam.json").read_text());seal=pre.pop("sha256");assert sha(pre)==seal and pre["source_ledger"]==LEDGER and pre["integrity"]=="PASS"
    # The preaudit's aggregate future outcomes are NOT model inputs.
    results=[evaluate(groups,a,a=="FULL_SCORE_R392") for a in ARMS]
    assert len({x["warm_sha256"] for x in results})==1
    assert len({x["heldout_rows"] for x in results})==len({x["heldout_settlements"] for x in results})==1
    assert all([z["unique"] for z in x["runs"]]==[z["unique"] for z in results[0]["runs"]] for x in results)
    out={"schema":"janus.swarm.r392.full.score.replay.v1","status":"REPLAY_COMPLETE__NATIVE_HOLD","source_ledger":LEDGER,"preserved_latest_checkpoint":CHECKPOINT,"start_checkpoint":"4a9854dface5d97cf77c0f4a00c20d426e5f4f25769eccb7054b14ef2a4c2813","preaudit_sha256":seal,"warmup_runs":12,"heldout_runs":36,"results":results,"market_credits":0,"gs_changed":False,"native_admission":"HOLD","limitations":["Historical observations fixed; cannot establish live sampling, timing, novelty or roster-size causal benefit.","All four arms start earlier checkpoint with common warmup; latest checkpoint untouched; historical replay candidate not eligible to replace latest weights.","Local telemetry score prototype; other organs UNKNOWN; no live interface or full federation.","EGO predictions target explicit deterministic rule flags, not future subjective/independent verdicts; preaudit full-window outcomes excluded from learner.","Score-conditioned agent weights trained online; no independent test set beyond chronological prequential windows; multiple comparisons.","Phrase snapshots written at end of job, no durable mid-run uploads; exact mid-phrase resumption not tested."]}
    Path("r392-report.json").write_text(json.dumps(out,indent=2)+"\n")
    print("R392_REPORT "+canonical({**out,"results":[{k:v for k,v in x.items() if k!="runs"} for x in results]}),flush=True)
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="preaudit":preaudit()
    else:main()
