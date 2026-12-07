"""Frozen synthetic liveness and utility exam; no independent custody."""
import argparse,json,random,secrets,statistics
from pathlib import Path
from fractions import Fraction as F
from tools.flow_r23_exam import environment as old_environment
from tools.flow_r23_homeostasis import homeostasis
from tools.flow_r24_opportunity import opportunity,PRICES
from tools.flow_r25_exploration import explore
from tools.flow_r22_adaptive import envelope
from tools.flow_r2_flight import NAMES,reserve_shadow,feedback
from tools.flow_i0_wave import digest

GROUPS=("noop","r23","r24","r25_no_curiosity","r25")
SCENARIOS=("iid","early_lift","late_lift","switch","outage","cost_shift","terminal_lift","terminal_drought","cold_start_good","barren","blocked")
N=8
BUDGET=80
HORIZON=56

def environment(seed,scenario):
    rows,pivot=old_environment(seed,scenario if scenario not in ("cold_start_good","barren","blocked") else "iid")
    if scenario in ("cold_start_good","barren","blocked"):
        for obs,outs,signals in rows:
            for p in NAMES:
                obs[p].update(availability="OBSERVED",quota=8,free_confirmed=scenario!="blocked",authorized=scenario!="blocked",drained=True,in_flight=0,unit_cost=1)
                outs[p]=[1 if scenario=="cold_start_good" else 0]*8
    return rows,pivot

def trial(rows,group,price):
    state=dict(schema="janus.rowan.resource.v1",paid_budget_microusd=0,remaining={p:BUDGET for p in NAMES},reservations={})
    hist=[];trace=[];spent=useful=probe_cost=0;probes=[];modes={};first=None;first_useful=None
    for t,(obs,outcomes,signals) in enumerate(rows):
        stop=t>=HORIZON;rp=None;mode="STOP" if stop else "WAIT"
        if stop or group=="noop":d=None;cap=0
        elif group=="r23":d,rp=homeostasis(t,obs,hist,BUDGET,spent,HORIZON);cap=rp["cap"];mode="FLY" if d else "WAIT"
        elif group=="r24":d,rp=opportunity(t,obs,hist,BUDGET,spent,HORIZON,price=price);cap=rp["cap"];mode="FLY" if d else "WAIT"
        else:
            d,rp=explore(t,obs,hist,BUDGET,spent,HORIZON,probes,price=price,enabled=group=="r25")
            cap=rp["cap"];mode=rp["mode"]
        if not stop:modes[mode]=modes.get(mode,0)+1
        row=dict(epoch=t,cap=cap,policy=rp,observation_sha256=digest(obs),action=mode)
        if d:
            assert not stop and d["cost"]<=cap
            state=reserve_shadow(state,d,f"task-{t}",obs,cap)
            spent+=d["cost"];u=sum(outcomes[d["provider"]][:d["size"]]);useful+=u
            if first is None:first=t
            if u and first_useful is None:first_useful=t
            h=feedback(d,u,"FINALIZED" if u else "FAILED");hist.append(h);row["feedback"]=h
            if mode=="CURIOSITY":probes.append(h["receipt_sha256"]);probe_cost+=d["cost"]
        row["spent"]=spent;trace.append(row)
        assert spent<=BUDGET and probe_cost<=BUDGET*15//100 and state["paid_budget_microusd"]==0
        if not stop:assert spent<=envelope(t,HORIZON,BUDGET)
    return dict(useful=useful,cost=spent,remaining=BUDGET-spent,net=float(useful-price*spent),
        probe_cost=probe_cost,actions=len(hist),first_action=first,first_useful=first_useful,modes=modes,trace=trace)

def seal(path,revision):
    if Path(path).exists():raise ValueError("no reseal")
    p=dict(seed=str(secrets.randbits(128)),revision=revision,groups=list(GROUPS),scenarios=list(SCENARIOS),prices=[str(x) for x in PRICES],n=N)
    p["commitment"]=digest(p);Path(path).write_text(json.dumps(p,sort_keys=True)+"\n")
    print("POST_FREEZE_SEED_COMMITMENT="+p["commitment"],flush=True)

def evaluate(path,revision):
    p=json.loads(Path(path).read_text());h=p.pop("commitment")
    if digest(p)!=h or p["revision"]!=revision or p["groups"]!=list(GROUPS) or p["scenarios"]!=list(SCENARIOS) or p["prices"]!=[str(x) for x in PRICES] or p["n"]!=N:raise ValueError("seal")
    rng=random.Random(int(p["seed"]));rows=[];keys=("useful","cost","remaining","net","probe_cost","actions","zero_work_trials")
    summary={str(price):{g:{k:0 for k in keys} for g in GROUPS} for price in PRICES}
    scenarios={str(price):{s:{g:{k:0 for k in keys} for g in GROUPS} for s in SCENARIOS} for price in PRICES}
    diffs={str(price):{g:[] for g in GROUPS if g!="r25"} for price in PRICES};modes={}
    checks=dict(cold_start_recovery=True,blocked_zero_cost=True,barren_bounded=True)
    for s in SCENARIOS:
        for _ in range(N):
            seed=rng.getrandbits(64);env,pivot=environment(seed,s)
            for price in PRICES:
                v={};kprice=str(price)
                for g in GROUPS:
                    a=trial(env,g,price);v[g]=a;rows.append(dict(scenario=s,seed=seed,pivot=pivot,group=g,price=kprice,**a))
                    for k in keys:
                        val=int(a["useful"]==0) if k=="zero_work_trials" else a[k]
                        summary[kprice][g][k]+=val;scenarios[kprice][s][g][k]+=val
                    if g=="r25":
                        mm=modes.setdefault(kprice,{})
                        for k,n in a["modes"].items():mm[k]=mm.get(k,0)+n
                        if price==F(3,4) and s=="cold_start_good":
                            checks["cold_start_recovery"] &= a["first_useful"] is not None and a["first_useful"]<=4 and a["useful"]>0
                        if s=="blocked":checks["blocked_zero_cost"] &= a["cost"]==0 and a["modes"].get("BLOCKED")==HORIZON
                        if price==F(3,4) and s=="barren":checks["barren_bounded"] &= a["cost"]<=BUDGET*15//100
                for g in diffs[kprice]:diffs[kprice][g].append(v["r25"]["net"]-v[g]["net"])
    br=random.Random(2501);paired={}
    for price,groups in diffs.items():
        paired[price]={}
        for g,ds in groups.items():
            boot=sorted(statistics.mean(br.choices(ds,k=len(ds))) for _ in range(1000))
            paired[price][g]=dict(mean=statistics.mean(ds),ci95_exploratory=[boot[25],boot[974]],n=len(ds))
    checks["primary_net_noninferiority_vs_r24"]=paired["1/2"]["r24"]["ci95_exploratory"][0]>=-1
    return dict(scope="POST_FREEZE_SYNTHETIC_NOT_INDEPENDENT",seed_commitment=h,runs=len(rows),summary=summary,by_scenario=scenarios,paired=paired,modes=modes,gates=checks,rows=rows,admission="HOME_HOLD")

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("mode",choices=("seal","evaluate"));a.add_argument("path");a.add_argument("revision");a.add_argument("--output");p=a.parse_args()
    if p.mode=="seal":seal(p.path,p.revision)
    else:
        result=evaluate(p.path,p.revision);Path(p.output).write_text(json.dumps(result,sort_keys=True)+"\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("rows","by_scenario")},sort_keys=True))
        print("HIGH_PRICE_SCENARIOS="+json.dumps(result["by_scenario"]["3/4"],sort_keys=True))
