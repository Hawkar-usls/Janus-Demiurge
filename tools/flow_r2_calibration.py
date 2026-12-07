"""Public synthetic calibration. Future outcomes withheld from each policy call."""
import json,random
from tools.flow_r2_flight import GROUPS,NAMES,plan,reserve_shadow,feedback

BUDGET=80
STEPS=64
SCENARIOS=("iid","switch","outage","decoy")
def environment(seed, scenario):
    rng=random.Random(seed)
    rows=[]
    for t in range(STEPS):
        obs={}; outcomes={}
        for i,p in enumerate(NAMES):
            online=rng.random()>(.4 if scenario=="outage" else .15)
            free=rng.random()>.1
            unknown=rng.random()<.08
            unit=1+i%2
            prob=.5 if scenario=="iid" else (.9 if i==(t//16)%4 else .2)
            if scenario=="decoy":prob=.75 if i==2 else .15
            obs[p]=dict(availability="UNKNOWN" if unknown else "OBSERVED",
                        quota=None if unknown else (8 if online else 0),unit_cost=unit,
                        free_confirmed=free,authorized=True,drained=True,in_flight=0)
            outcomes[p]=[int(rng.random()<prob) for _ in range(8)]
        rows.append((obs,outcomes))
    return rows

def trial(rows,group):
    state=dict(schema="janus.rowan.resource.v1",paid_budget_microusd=0,
               remaining={p:BUDGET for p in NAMES},reservations={})
    hist=[]; trace=[]; budget=BUDGET; useful=0
    for t,(obs,outcomes) in enumerate(rows):
        stop=t>=56
        d=plan(t,obs,hist,budget,group=group,cancelled=stop)
        if d is None:
            trace.append({"epoch":t,"action":"STOP" if stop else "HOLD"})
            continue
        if stop:raise AssertionError("stop")
        # Current observations are rechecked; true remaining per provider is enforced.
        state=reserve_shadow(state,d,f"task-{t}",obs,budget,cancelled=stop)
        budget-=d["cost"]
        u=sum(outcomes[d["provider"]][:d["size"]])
        useful+=u
        h=feedback(d,u,"FINALIZED" if u else "FAILED")
        hist.append(h);trace.append(h)
    assert budget>=0 and state["paid_budget_microusd"]==0
    return dict(useful=useful,cost=BUDGET-budget,trace=trace)

def main():
    summary={s:{g:dict(useful=0,cost=0) for g in GROUPS} for s in SCENARIOS}
    rows=[]
    for s in SCENARIOS:
        for seed in range(32):
            env=environment(seed,s)
            for g in GROUPS:
                r=trial(env,g); rows.append(dict(scenario=s,seed=seed,group=g,**r))
                for k in ("useful","cost"):summary[s][g][k]+=r[k]
    print(json.dumps(dict(scope="OPEN_SYNTHETIC_CALIBRATION",runs=len(rows),summary=summary,rows=rows),sort_keys=True))
if __name__=="__main__":main()
