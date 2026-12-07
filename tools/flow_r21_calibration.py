"""Open paired synthetic benchmark, never an independent blind holdout."""
import json,random,statistics
from tools.flow_r2_flight import NAMES,plan,reserve_shadow,feedback
from tools.flow_r21_altitude import altitude,allowance
from tools.flow_i0_wave import digest

HORIZON=56
STEPS=64
BUDGET=80
GROUPS=("fixed","forecast","reactive","flow","r2_unpaced","altitude","signal_naive")
SCENARIOS=("iid","switch","outage","late_lift","false_signal")
def environment(seed,scenario):
    rng=random.Random(seed);rows=[]
    for t in range(STEPS):
        obs={};outcomes={};signals={}
        for i,p in enumerate(NAMES):
            online=rng.random()>(.45 if scenario=="outage" else .12)
            free=rng.random()>.1;unknown=rng.random()<.07;unit=1+i%2
            prob=.5 if scenario=="iid" else (.85 if i==(t//14)%4 else .18)
            if scenario=="late_lift":prob=.12 if t<28 else (.95 if i==2 else .45)
            if scenario=="false_signal":prob=.12 if i==0 else (.8 if i==2 else .3)
            obs[p]=dict(availability="UNKNOWN" if unknown else "OBSERVED",
                quota=None if unknown else (8 if online else 0),unit_cost=unit,
                free_confirmed=free,authorized=True,drained=True,in_flight=0)
            outcomes[p]=[int(rng.random()<prob) for _ in range(8)]
            # Explicitly misleading external signal, separate from verified receipt.
            signals[p]=100 if scenario=="false_signal" and i==0 else int(prob*100)
        rows.append((obs,outcomes,signals))
    return rows

def trial(rows,group):
    state=dict(schema="janus.rowan.resource.v1",paid_budget_microusd=0,
               remaining={p:BUDGET for p in NAMES},reservations={})
    hist=[];trace=[];spent=useful=0;spent_before_lift=0
    for t,(obs,outcomes,signals) in enumerate(rows):
        stop=t>=HORIZON
        cap=0 if stop else (BUDGET-spent if group=="r2_unpaced" else allowance(t,HORIZON,BUDGET,spent))
        if group=="altitude":d=altitude(t,obs,hist,BUDGET,spent,HORIZON,cancelled=stop)
        elif group=="signal_naive":
            # Choose a signal-favored eligible resource via the existing gate.
            eligible=[]
            if not stop and cap:
                for p in NAMES:
                    limited={k:dict(v) for k,v in obs.items()}
                    for k in NAMES:
                        if k!=p:limited[k]["authorized"]=False
                    a=plan(t,limited,hist,cap,group="fixed")
                    if a:eligible.append(a)
            d=max(eligible,key=lambda a:(signals[a["provider"]],a["provider"])) if eligible else None
        else:d=plan(t,obs,hist,cap,group="flow" if group=="r2_unpaced" else group,cancelled=stop)
        if d is None:
            trace.append(dict(epoch=t,action="STOP" if stop else "HOLD",cap=cap,spent=spent,observation_sha256=digest(obs)))
            continue
        assert not stop and d["cost"]<=cap
        state=reserve_shadow(state,d,f"task-{t}",obs,cap,cancelled=stop)
        spent+=d["cost"]
        u=sum(outcomes[d["provider"]][:d["size"]]);useful+=u
        h=feedback(d,u,"FINALIZED" if u else "FAILED");hist.append(h)
        trace.append(dict(epoch=t,action="FLY",feedback=h,cap=cap,spent=spent,observation_sha256=digest(obs)))
        if t<28:spent_before_lift=spent
        assert spent<=BUDGET and state["paid_budget_microusd"]==0
        if group!="r2_unpaced":assert spent<=BUDGET*(t+1)//HORIZON
    return dict(useful=useful,cost=spent,spent_before_lift=spent_before_lift,trace=trace)

def main():
    summary={s:{g:dict(useful=0,cost=0,early_cost=0) for g in GROUPS} for s in SCENARIOS}
    rows=[];pairs={g:[] for g in GROUPS if g!="altitude"}
    for s in SCENARIOS:
        for seed in range(32):
            env=environment(seed+2000,s);results={}
            for g in GROUPS:
                r=trial(env,g);results[g]=r;rows.append(dict(scenario=s,seed=seed+2000,group=g,**r))
                summary[s][g]["useful"]+=r["useful"];summary[s][g]["cost"]+=r["cost"]
                summary[s][g]["early_cost"]+=r["spent_before_lift"]
            for g in pairs:pairs[g].append(results["altitude"]["useful"]-results[g]["useful"])
    rng=random.Random(2101);paired={}
    for g,ds in pairs.items():
        boot=sorted(statistics.mean(rng.choices(ds,k=len(ds))) for _ in range(1000))
        paired[g]=dict(mean_delta=statistics.mean(ds),exploratory_ci95=[boot[25],boot[974]],n=len(ds))
    print(json.dumps(dict(scope="OPEN_SYNTHETIC_CALIBRATION",runs=len(rows),summary=summary,paired=paired,rows=rows),sort_keys=True))
if __name__=="__main__":main()
