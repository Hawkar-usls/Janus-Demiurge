"""R3.9.3A: persistence teacher, residual and error prediction.
Offline chronological research, no paid calls or replacement of inherited agents."""
import json,math,statistics,copy,sys
from pathlib import Path
from swarm_full_score_r392 import load,sha,canonical,critic_flags,review,clip,sigmoid,dot
from swarm_live_r391 import restore
TARGET="4b84ff9c38864d83a3869bf83a2919d0ee38a719"
LATEST="29d5e86c122aa4e74470b3eff428f7d80f65573d017a453ff01e7cd4ad1caf52"
WARM=12
def mean(v):return statistics.mean(v) if v else 0.
def preaudit():
    r,groups=load()
    prev=json.loads(Path("previous/r392-report.json").read_text())
    assert prev["source_ledger"]==r["ledger_sha256"] and prev["preserved_latest_checkpoint"]==LATEST
    full=next(x for x in prev["results"] if x["arm"]=="FULL_SCORE_R392")
    old=next(x for x in prev["results"] if x["arm"]=="PREDICTIVE_R391")
    a={"target":TARGET,"integrity":"PASS","price_regression":full["price_mae"]>old["price_mae"],"f2_regression":full["forecast_metrics"]["2"]["mae"]>full["forecast_metrics"]["2"]["baseline"],"ego_brier":full["ego_brier"],"critic":review(TARGET,{"SCIENTIFIC_FALSIFICATION":{"verdict":"FAIL","receipt_sha256":sha(prev),"change_sha":TARGET}}),"market_credits":0,"native_admission":"HOLD"}
    a["sha256"]=sha(a);Path("ego-r393-pre.json").write_text(canonical(a)+"\n");print("EGO_R393_PRE "+canonical(a),flush=True)
class Head:
    def __init__(self,n):
        self.w=[0.]*n;self.mag=[0.]*n;self.count=0;self.history=[];self.abs_history=[]
    def issue(self,x):
        p=clip(dot(self.w,x),-2,2);m=clip(dot(self.mag,x),0,5)
        # Gate uses only previously settled pairs; require positive margin, no lookahead.
        v=self.history[-48:];trust=len(v)>=24 and mean([a for a,b in v])<.98*mean([b for a,b in v])
        return {"residual":p,"magnitude":m,"magnitude_baseline":mean(self.abs_history[-48:]),"gated":p if trust else 0.,"gate":trust,"x":x}
    def settle(self,q,y):
        p=q["residual"];m=q["magnitude"];x=q["x"]
        self.history.append([abs(y-p),abs(y)]);self.abs_history.append(abs(y));self.count+=1
        self.w=[clip(w+.035*clip(y-p,-2,2)*z,-3,3) for w,z in zip(self.w,x)]
        self.mag=[clip(w+.035*clip(abs(y)-m,-2,2)*z,-5,5) for w,z in zip(self.mag,x)]
        return {"baseline":abs(y),"residual":abs(y-p),"gated":abs(y-q["gated"]),"magnitude":abs(abs(y)-m),"magnitude_baseline":abs(abs(y)-q["magnitude_baseline"]),"gate":int(q["gate"])}
def feat(ob,move,ema,interval,future,ego,last_loss,quota):
    # Named metric groups, explicit ablation masks; all are causal at issuance.
    return [1.,clip(ob["imbalance"],-1,1),clip(ob["spread_bps"]/2),clip(move/2,-1,1),ema,interval/1.25,clip(last_loss/2),*[clip(future[str(h)]["entropy"]/12) for h in (1,2,3)],*[clip(future[str(h)]["confidence"]) for h in (1,2,3)],*ego,quota["x-credits-remaining"]/quota["x-credits-limit"]]
MASKS={"MARKET_ONLY":set(range(1,4))|{0},"FULL":set(range(17)),"NO_EGO":set(range(17))-set(range(13,16)),"NO_TACHYON":set(range(17))-set(range(7,13)),"NO_FLOW_KEY":set(range(17))-{5,16}}
def masked(x,k):return [v if i in MASKS[k] else 0. for i,v in enumerate(x)]
def summarize(rows):
    return {k:mean([r[k] for r in rows]) for k in ("baseline","residual","gated","magnitude","magnitude_baseline","gate")}|{"n":len(rows)}
def test():
    h=Head(2);x=[1.,.2];q=h.issue(x)
    assert q["residual"]==q["gated"]==0.
    assert h.count==0
    h.settle(q,1.);assert h.count==1 and h.w!=[0.,0.] and q["residual"]==0.
    assert len(masked([1.]*17,"FULL"))==17 and sum(masked([1.]*17,"NO_EGO"))==14
    print("R393_UNIT_PASS",flush=True)
def main():
    test();r,groups=load();a=json.loads(Path("preaudit/ego-r393-pre.json").read_text());s=a.pop("sha256");assert sha(a)==s and a["integrity"]=="PASS"
    d,c,_=restore()
    # Inherited R39 Tachyon serves causal comparator; latest R391 checkpoint untouched.
    heads={k:{"price":Head(17),**{str(h):Head(17) for h in (1,2,3)}} for k in MASKS}
    ego_w=[[0.]*17 for _ in range(3)];ego_hits=[0]*3;ego_count=0;last_flags=None;last_x=[1.]+[0.]*16
    all_rows={k:{t:[] for t in ("price","1","2","3")} for k in MASKS};events=[];run_stats=[];teacher=0;teacher_error=0.;ema=.75;interval=d["interval"];last_loss=0.;teacher_targets=[]
    for run,rows in groups.items():
        warm=run<=WARM;c.begin();pending=None;future_pending=[];seen=set();prev=None;run_losses=[];run_f2=[];run_base=[];run_ego=[sigmoid(dot(w,last_x)) for w in ego_w]
        prevalence=[(v+1)/(ego_count+2) for v in ego_hits];ego_pre={"run":run,"probabilities":run_ego,"past_prevalence":prevalence,"state":sha(last_x)}
        print("R393_EGO_FORECAST "+canonical({"run":run,"sha256":sha(ego_pre),"forecast":run_ego}),flush=True)
        ego_x=last_x[:]
        for j,row in enumerate(rows):
            ob=row["observation"];unique=ob["levels_sha256"] not in seen
            ema=.85*ema+.15*int(unique);interval=clip(interval*(.94 if unique else 1.25),.25,1.25)
            entropy=12*(1-ema)
            for old in future_pending[:]:
                if old["target"]!=j:continue
                future_pending.remove(old);y=entropy-old["anchor"];t=old["h"]
                for k in MASKS:
                    z=heads[k][t].settle(old["q"][k],y)
                    if not warm:all_rows[k][t].append(z)
                    if k=="FULL" and t=="2":run_f2.append(z)
            move=0.
            if unique:
                seen.add(ob["levels_sha256"])
                move=10000*math.log(ob["mid"]/prev) if prev else 0.
                if pending:
                    y=10000*math.log(ob["mid"]/pending["mid"])
                    for k in MASKS:
                        z=heads[k]["price"].settle(pending["q"][k],y)
                        if not warm:all_rows[k]["price"].append(z)
                        if k=="FULL":run_losses.append(z["gated"]);run_base.append(z["baseline"]);last_loss=z["gated"]
                prev=ob["mid"]
            c.tachyon.observe(entropy);future=c.tachyon.issue()
            x=feat(ob,move,ema,interval,future,run_ego,last_loss,row["quota"]);assert len(x)==17
            last_x=x[:]
            # Exact deterministic teacher is hard-wired, not called learned competence.
            # Price return teacher=0; entropy teacher=current entropy, for each horizon.
            teacher+=4;teacher_error+=abs(0.)+sum(abs(entropy-entropy) for h in (1,2,3))
            entry={"run":run,"slot":j,"teacher":{"price_return":0.,"entropy":entropy},"metrics":x,"source_receipt":row["receipt_sha256"],"forecasts":{}}
            if unique:
                pending={"mid":ob["mid"],"q":{k:heads[k]["price"].issue(masked(x,k)) for k in MASKS}}
                entry["forecasts"]["price"]=pending["q"]
            for h in (1,2,3):
                t=str(h);q={k:heads[k][t].issue(masked(x,k)) for k in MASKS}
                future_pending.append({"target":j+h,"anchor":entropy,"h":t,"q":q});entry["forecasts"][t]=q
            events.append({"sha256":sha(entry),"event":entry})
        flags=critic_flags(mean(run_losses),mean(run_base),mean([z["gated"] for z in run_f2]),mean([z["baseline"] for z in run_f2]),len(seen)/len(rows))
        run_stats.append({"run":run,"warm":warm,"ego_precommit":ego_pre,"ego_sha256":sha(ego_pre),"flags":flags,"brier":mean([(p-y)**2 for p,y in zip(run_ego,flags)]),"prevalence_brier":mean([(p-y)**2 for p,y in zip(prevalence,flags)]),"uniform_brier":.25,"hard_previous_brier":mean([(p-y)**2 for p,y in zip(last_flags or [.5]*3,flags)])})
        for i,y in enumerate(flags):
            ego_w[i]=[clip(v+.08*(y-run_ego[i])*z,-5,5) for v,z in zip(ego_w[i],ego_x)];ego_hits[i]+=y
        ego_count+=1;last_flags=flags
    held=run_stats[WARM:];result={k:{t:summarize(v) for t,v in z.items()} for k,z in all_rows.items()}
    # Comparison of candidate vs exact baseline on identical targets. No posthoc promotion.
    state={"heads":{k:{t:vars(h) for t,h in v.items()} for k,v in heads.items()},"ego_weights":ego_w,"ego_hits":ego_hits,"ego_count":ego_count,"last_x":last_x,"last_flags":last_flags,"tachyon":c.snapshot(),"ema":ema,"interval":interval}
    out={"schema":"janus.swarm.r393a.persistence.teacher.v1","status":"REPLAY_COMPLETE__NATIVE_HOLD","teacher_identity":{"evaluations":teacher,"error":teacher_error,"kind":"EXACT_CONSTRUCTION_NOT_LEARNED"},"source_ledger":r["ledger_sha256"],"retained_checkpoint":LATEST,"preaudit_sha256":s,"warmup_runs":12,"heldout_runs":36,"results":result,"ego":{"n":len(held)*3,**{k:mean([v[k] for v in held]) for k in ("brier","prevalence_brier","uniform_brier","hard_previous_brier")}},"checkpoint_sha256":sha(state),"ledger_sha256":sha(events),"market_credits":0,"gs_changed":False,"native_admission":"HOLD","limitations":["Same historical data as R392, exploratory not fresh blind replication.","Exact teacher identity is deterministic; learned ability is residual and absolute error prediction.","Metric ablation isolates local feature families, not all organ tracks. No agent orchestration comparison yet.","Gates use past settled results only; no guaranteed future advantage. EGO predicts fixed rules, not independent critic judgment.","No latest checkpoint replacement; candidate heads separate. No real-time sampling effects."]}
    for name,obj in (("report",out),("checkpoint",state),("events",events),("ego-windows",run_stats)):Path("r393-"+name+".json").write_text(canonical(obj)+"\n")
    print("R393_REPORT "+canonical(out),flush=True)
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="preaudit":preaudit()
    else:main()
