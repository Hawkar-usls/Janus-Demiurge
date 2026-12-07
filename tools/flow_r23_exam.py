"""Frozen paired synthetic exam; not independent AIFC ratification."""
import argparse,json,random,secrets,statistics
from pathlib import Path
from tools.flow_r22_exam import environment as old_environment
from tools.flow_r22_adaptive import adaptive,envelope
from tools.flow_r21_altitude import altitude,allowance
from tools.flow_r23_homeostasis import homeostasis
from tools.flow_r2_flight import NAMES,reserve_shadow,feedback
from tools.flow_i0_wave import digest

GROUPS=("r21","r22_linear","r22_adaptive","r23_no_terminal","r23")
SCENARIOS=("iid","early_lift","late_lift","switch","outage","false_signal","drought","cost_shift","terminal_lift","terminal_drought")
BUDGET=80
HORIZON=56
N=16
# Exploratory decision gates, frozen prior to randomized run. Joint gate vs both R2.2 controls.
MARGIN=0.5

def environment(seed,scenario):
    rows,pivot=old_environment(seed,scenario if not scenario.startswith("terminal") else "iid")
    if scenario.startswith("terminal"):
        rng=random.Random(seed^0xF103);pivot=44
        for t,(obs,outs,sig) in enumerate(rows):
            for p in NAMES:
                prob=(.18 if t<pivot else .9) if scenario=="terminal_lift" else (.75 if t<pivot else .02)
                outs[p]=[int(rng.random()<prob) for _ in range(8)]
    return rows,pivot

def trial(rows,group,pivot):
    state=dict(schema="janus.rowan.resource.v1",paid_budget_microusd=0,remaining={p:BUDGET for p in NAMES},reservations={})
    hist=[];trace=[];spent=useful=late_cost=late_useful=0;modes={}
    for t,(obs,outcomes,signals) in enumerate(rows):
        stop=t>=HORIZON;rp=None
        if stop:d=None;cap=0
        elif group=="r21":
            cap=allowance(t,HORIZON,BUDGET,spent);d=altitude(t,obs,hist,BUDGET,spent,HORIZON)
        elif group.startswith("r22"):
            d,rp=adaptive(t,obs,hist,BUDGET,spent,HORIZON,linear=group=="r22_linear");cap=rp["cap"]
        else:
            d,rp=homeostasis(t,obs,hist,BUDGET,spent,HORIZON,terminal=group=="r23");cap=rp["cap"]
            modes[rp["mode"]]=modes.get(rp["mode"],0)+1
        row=dict(epoch=t,cap=cap,policy=rp,observation_sha256=digest(obs),action="STOP" if stop else "HOLD")
        if d:
            assert not stop and d["cost"]<=cap
            state=reserve_shadow(state,d,f"task-{t}",obs,cap)
            spent+=d["cost"];u=sum(outcomes[d["provider"]][:d["size"]]);useful+=u
            if t>=44:late_cost+=d["cost"];late_useful+=u
            h=feedback(d,u,"FINALIZED" if u else "FAILED");hist.append(h);row.update(action="FLY",feedback=h)
        row["spent"]=spent;trace.append(row)
        assert spent<=BUDGET and state["paid_budget_microusd"]==0
        if not stop:assert spent<=envelope(t,HORIZON,BUDGET)
    return dict(useful=useful,cost=spent,remaining=BUDGET-spent,late_cost=late_cost,late_useful=late_useful,modes=modes,trace=trace)

def seal(path,revision):
    if Path(path).exists():raise ValueError("no reseal")
    packet=dict(seed=str(secrets.randbits(128)),revision=revision,groups=list(GROUPS),scenarios=list(SCENARIOS),n=N)
    packet["commitment"]=digest(packet);Path(path).write_text(json.dumps(packet,sort_keys=True)+"\n")
    print("POST_FREEZE_SEED_COMMITMENT="+packet["commitment"],flush=True)

def evaluate(path,revision):
    p=json.loads(Path(path).read_text());h=p.pop("commitment")
    if digest(p)!=h or p["revision"]!=revision or p["groups"]!=list(GROUPS) or p["scenarios"]!=list(SCENARIOS) or p["n"]!=N:raise ValueError("seal")
    rng=random.Random(int(p["seed"]));rows=[];keys=("useful","cost","remaining","late_cost","late_useful")
    summary={s:{g:{k:0 for k in keys} for g in GROUPS} for s in SCENARIOS}
    diffs={g:[] for g in GROUPS if g!="r23"};modes={}
    for s in SCENARIOS:
        for _ in range(N):
            seed=rng.getrandbits(64);env,pivot=environment(seed,s);v={}
            for g in GROUPS:
                a=trial(env,g,pivot);v[g]=a;rows.append(dict(scenario=s,seed=seed,pivot=pivot,group=g,**a))
                for k in keys:summary[s][g][k]+=a[k]
                if g=="r23":
                    for k,n in a["modes"].items():modes[k]=modes.get(k,0)+n
            for g in diffs:diffs[g].append((v["r23"]["useful"]-v[g]["useful"],v["r23"]["cost"]-v[g]["cost"]))
    br=random.Random(2301);paired={}
    for g,d in diffs.items():
        result={}
        # Bonferroni exploratory 98.75% intervals for 4 endpoints vs two R2.2 controls.
        for j,k in enumerate(("useful","cost")):
            ds=[x[j] for x in d]
            boot=sorted(statistics.mean(br.choices(ds,k=len(ds))) for _ in range(2000))
            result[k]=dict(mean=statistics.mean(ds),ci9875_exploratory=[boot[12],boot[1987]])
        paired[g]=result
    gates={g:dict(utility_noninferiority=paired[g]["useful"]["ci9875_exploratory"][0]>=-MARGIN,
                  cost_superiority=paired[g]["cost"]["ci9875_exploratory"][1]<0) for g in ("r22_linear","r22_adaptive")}
    return dict(scope="POST_FREEZE_SYNTHETIC_NOT_INDEPENDENT",seed_commitment=h,runs=len(rows),summary=summary,paired=paired,modes=modes,exploratory_gates=gates,rows=rows,admission="HOME_HOLD")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("seal","evaluate"));p.add_argument("path");p.add_argument("revision");p.add_argument("--output");a=p.parse_args()
    if a.mode=="seal":seal(a.path,a.revision)
    else:
        result=evaluate(a.path,a.revision);Path(a.output).write_text(json.dumps(result,sort_keys=True)+"\n")
        print(json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True))
