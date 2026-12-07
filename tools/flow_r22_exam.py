"""Post-freeze randomized synthetic evaluation. Not independently administered."""
import argparse,json,random,secrets,statistics,hashlib
from pathlib import Path
from tools.flow_r2_flight import NAMES,plan,reserve_shadow,feedback
from tools.flow_r21_altitude import altitude,allowance
from tools.flow_r22_adaptive import adaptive,envelope
from tools.flow_i0_wave import digest

GROUPS=("fixed_paced","forecast_paced","r21","r22_linear","r22_adaptive")
SCENARIOS=("iid","early_lift","late_lift","switch","outage","false_signal","drought","cost_shift")
BUDGET=80
HORIZON=56
STEPS=64
N=20

def environment(seed,scenario):
    rng=random.Random(seed); rows=[]
    pivot=rng.randrange(12,40); preferred=rng.randrange(4)
    for t in range(STEPS):
        obs={};outcomes={};signals={}
        for i,p in enumerate(NAMES):
            online=rng.random()>(.5 if scenario=="outage" else .13)
            unknown=rng.random()<.08;free=rng.random()>.1
            unit=1+i%2 if scenario!="cost_shift" else 1+(i+(t>=pivot))%2
            prob=.5
            if scenario=="early_lift":prob=.85 if t<pivot else .16
            if scenario=="late_lift":prob=.12 if t<pivot else (.95 if i==preferred else .5)
            if scenario in ("switch","outage","cost_shift"):prob=.85 if i==(preferred+(t>=pivot))%4 else .18
            if scenario=="false_signal":prob=.10 if i==preferred else (.82 if i==(preferred+1)%4 else .4)
            if scenario=="drought":prob=.06 if pivot<=t<pivot+12 else .63
            obs[p]=dict(availability="UNKNOWN" if unknown else "OBSERVED",quota=None if unknown else (8 if online else 0),
                unit_cost=unit,free_confirmed=free,authorized=True,drained=True,in_flight=0)
            outcomes[p]=[int(rng.random()<prob) for _ in range(8)]
            signals[p]=100 if i==preferred else 0 # untrusted, never passed to policies
        rows.append((obs,outcomes,signals))
    return rows,pivot

def trial(rows,group,pivot):
    state=dict(schema="janus.rowan.resource.v1",paid_budget_microusd=0,
               remaining={p:BUDGET for p in NAMES},reservations={})
    hist=[];trace=[];spent=useful=0;early=0;opps=0;profiles={}
    for t,(obs,outcomes,signals) in enumerate(rows):
        stop=t>=HORIZON
        rp=None
        if stop:d=None;cap=0
        elif group.startswith("r22_"):
            d,rp=adaptive(t,obs,hist,BUDGET,spent,HORIZON,linear=group=="r22_linear")
            cap=rp["cap"];profiles[rp["profile"]]=profiles.get(rp["profile"],0)+1
        else:
            cap=allowance(t,HORIZON,BUDGET,spent)
            d=altitude(t,obs,hist,BUDGET,spent,HORIZON) if group=="r21" else plan(t,obs,hist,cap,group=group.split("_")[0])
        eligible=[p for p,o in obs.items() if o["availability"]=="OBSERVED" and o["quota"]>0 and o["free_confirmed"] and o["authorized"] and o["drained"] and not o["in_flight"]]
        if not stop:opps+=len(eligible)-(1 if d else 0)
        row=dict(epoch=t,cap=cap,profile=rp,eligible=eligible,observation_sha256=digest(obs))
        if d is None:row.update(action="STOP" if stop else "HOLD",spent=spent)
        else:
            assert not stop and d["cost"]<=cap
            state=reserve_shadow(state,d,f"task-{t}",obs,cap)
            spent+=d["cost"];u=sum(outcomes[d["provider"]][:d["size"]]);useful+=u
            h=feedback(d,u,"FINALIZED" if u else "FAILED");hist.append(h)
            row.update(action="FLY",feedback=h,spent=spent)
            assert spent<=BUDGET and state["paid_budget_microusd"]==0
        if t<pivot:early=spent
        if not stop:assert spent<=envelope(t,HORIZON,BUDGET)
        trace.append(row)
    return dict(useful=useful,cost=spent,before_pivot_cost=early,unselected_observed_options=opps,profiles=profiles,trace=trace)

def seal(path,revision):
    if Path(path).exists():raise ValueError("no reseal")
    seed=secrets.randbits(128)
    packet=dict(seed=str(seed),revision=revision,scenarios=list(SCENARIOS),n=N,groups=list(GROUPS))
    packet["commitment"]=digest(packet)
    Path(path).write_text(json.dumps(packet,sort_keys=True)+"\n")
    print("POST_FREEZE_SEED_COMMITMENT="+packet["commitment"],flush=True)

def evaluate(path,revision):
    packet=json.loads(Path(path).read_text());commitment=packet.pop("commitment")
    if digest(packet)!=commitment or packet["revision"]!=revision or packet["scenarios"]!=list(SCENARIOS) or packet["groups"]!=list(GROUPS) or packet["n"]!=N:raise ValueError("seal")
    rng=random.Random(int(packet["seed"]));rows=[]
    summary={s:{g:dict(useful=0,cost=0,before_pivot_cost=0) for g in GROUPS} for s in SCENARIOS}
    pairs={g:[] for g in GROUPS if g!="r22_adaptive"};profiles={}
    for s in SCENARIOS:
        for _ in range(N):
            seed=rng.getrandbits(64);env,pivot=environment(seed,s);results={}
            for g in GROUPS:
                v=trial(env,g,pivot);results[g]=v;rows.append(dict(scenario=s,seed=seed,pivot=pivot,group=g,**v))
                for k in summary[s][g]:summary[s][g][k]+=v[k]
                if g=="r22_adaptive":
                    for k,n in v["profiles"].items():profiles[k]=profiles.get(k,0)+n
            for g in pairs:pairs[g].append(results["r22_adaptive"]["useful"]-results[g]["useful"])
    br=random.Random(2201);paired={}
    for g,ds in pairs.items():
        boot=sorted(statistics.mean(br.choices(ds,k=len(ds))) for _ in range(1000))
        paired[g]=dict(mean=statistics.mean(ds),ci95_exploratory=[boot[25],boot[974]],n=len(ds))
    result=dict(scope="POST_FREEZE_RANDOMIZED_SYNTHETIC_NOT_INDEPENDENT",seed_commitment=commitment,runs=len(rows),summary=summary,paired=paired,profiles=profiles,rows=rows,
        admission="HOLD_INDEPENDENCE_AND_LIVE_EVIDENCE")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("seal","evaluate"));p.add_argument("path");p.add_argument("revision");p.add_argument("--output");a=p.parse_args()
    if a.mode=="seal":seal(a.path,a.revision)
    else:
        result=evaluate(a.path,a.revision)
        Path(a.output).write_text(json.dumps(result,sort_keys=True)+"\n")
        print(json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True))
