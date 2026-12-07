"""Post-freeze randomized synthetic objective test; independent custody absent."""
import argparse,json,random,secrets,statistics
from fractions import Fraction as F
from pathlib import Path
from tools.flow_r23_exam import environment
from tools.flow_r23_homeostasis import homeostasis
from tools.flow_r22_adaptive import adaptive,envelope
from tools.flow_r24_opportunity import opportunity,PRICES
from tools.flow_r2_flight import NAMES,reserve_shadow,feedback
from tools.flow_i0_wave import digest

GROUPS=("r22_adaptive","r23","r24_zero_price","r24")
SCENARIOS=("iid","early_lift","late_lift","switch","outage","false_signal","cost_shift","terminal_lift","terminal_drought","drought")
N=12
BUDGET=80
HORIZON=56

def trial(rows,group,price):
    state=dict(schema="janus.rowan.resource.v1",paid_budget_microusd=0,remaining={p:BUDGET for p in NAMES},reservations={})
    hist=[];trace=[];spent=useful=0;modes={}
    for t,(obs,outcomes,signals) in enumerate(rows):
        stop=t>=HORIZON;rp=None
        if stop:d=None;cap=0
        elif group=="r22_adaptive":d,rp=adaptive(t,obs,hist,BUDGET,spent,HORIZON);cap=rp["cap"]
        elif group=="r23":d,rp=homeostasis(t,obs,hist,BUDGET,spent,HORIZON);cap=rp["cap"]
        else:
            d,rp=opportunity(t,obs,hist,BUDGET,spent,HORIZON,price=price,zero_price=group=="r24_zero_price");cap=rp["cap"]
            modes[rp["mode"]]=modes.get(rp["mode"],0)+1
        row=dict(epoch=t,cap=cap,policy=rp,observation_sha256=digest(obs),action="STOP" if stop else "WAIT")
        if d:
            assert not stop and d["cost"]<=cap
            state=reserve_shadow(state,d,f"task-{t}",obs,cap)
            spent+=d["cost"];u=sum(outcomes[d["provider"]][:d["size"]]);useful+=u
            h=feedback(d,u,"FINALIZED" if u else "FAILED");hist.append(h);row.update(action="FLY",feedback=h)
        row["spent"]=spent;trace.append(row)
        assert spent<=BUDGET and state["paid_budget_microusd"]==0
        if not stop:assert spent<=envelope(t,HORIZON,BUDGET)
    return dict(useful=useful,cost=spent,remaining=BUDGET-spent,net=float(useful-price*spent),modes=modes,trace=trace)

def seal(path,revision):
    if Path(path).exists():raise ValueError("no reseal")
    packet=dict(seed=str(secrets.randbits(128)),revision=revision,groups=list(GROUPS),scenarios=list(SCENARIOS),prices=[str(x) for x in PRICES],n=N)
    packet["commitment"]=digest(packet);Path(path).write_text(json.dumps(packet,sort_keys=True)+"\n")
    print("POST_FREEZE_SEED_COMMITMENT="+packet["commitment"],flush=True)

def evaluate(path,revision):
    p=json.loads(Path(path).read_text());h=p.pop("commitment")
    if digest(p)!=h or p["revision"]!=revision or p["groups"]!=list(GROUPS) or p["scenarios"]!=list(SCENARIOS) or p["prices"]!=[str(x) for x in PRICES] or p["n"]!=N:raise ValueError("seal")
    rng=random.Random(int(p["seed"]));rows=[];keys=("useful","cost","remaining","net")
    summary={str(price):{g:{k:0 for k in keys} for g in GROUPS} for price in PRICES}
    by_scenario={str(price):{s:{g:{k:0 for k in keys} for g in GROUPS} for s in SCENARIOS} for price in PRICES}
    diffs={str(price):{g:[] for g in GROUPS if g!="r24"} for price in PRICES};modes={}
    for s in SCENARIOS:
        for _ in range(N):
            seed=rng.getrandbits(64);env,pivot=environment(seed,s)
            for price in PRICES:
                v={};kprice=str(price)
                for g in GROUPS:
                    a=trial(env,g,price);v[g]=a;rows.append(dict(scenario=s,seed=seed,pivot=pivot,group=g,price=kprice,**a))
                    for k in keys:
                        summary[kprice][g][k]+=a[k];by_scenario[kprice][s][g][k]+=a[k]
                    if g=="r24":
                        mm=modes.setdefault(kprice,{})
                        for k,n in a["modes"].items():mm[k]=mm.get(k,0)+n
                for g in diffs[kprice]:diffs[kprice][g].append(v["r24"]["net"]-v[g]["net"])
    br=random.Random(2401);paired={}
    for price,groups in diffs.items():
        paired[price]={}
        for g,ds in groups.items():
            boot=sorted(statistics.mean(br.choices(ds,k=len(ds))) for _ in range(2000))
            paired[price][g]=dict(mean=statistics.mean(ds),ci9833_exploratory=[boot[16],boot[1983]],n=len(ds))
    # Primary price = 1/2, three comparisons; sensitivity prices descriptive only.
    gates={g:paired["1/2"][g]["ci9833_exploratory"][0]>0 for g in diffs["1/2"]}
    return dict(scope="POST_FREEZE_SYNTHETIC_NOT_INDEPENDENT",seed_commitment=h,runs=len(rows),summary=summary,by_scenario=by_scenario,paired=paired,modes=modes,primary_net_gates=gates,rows=rows,admission="HOME_HOLD")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("seal","evaluate"));p.add_argument("path");p.add_argument("revision");p.add_argument("--output");a=p.parse_args()
    if a.mode=="seal":seal(a.path,a.revision)
    else:
        result=evaluate(a.path,a.revision);Path(a.output).write_text(json.dumps(result,sort_keys=True)+"\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("rows","by_scenario")},sort_keys=True))
        print("PRIMARY_SCENARIOS="+json.dumps(result["by_scenario"]["1/2"],sort_keys=True))
