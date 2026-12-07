"""Synthetic paired exam, with separately supplied operational state fixtures."""
import json,random,secrets,statistics
from fractions import Fraction as F
from pathlib import Path
from tools.flow_r25_exam import environment as old_environment
from tools.flow_r25_exploration import explore
from tools.flow_r26_anarchy import sense,curiosity,Snapshot
from tools.flow_r2_flight import NAMES,reserve_shadow,feedback
from tools.flow_r22_adaptive import envelope
from tools.flow_i0_wave import digest

GROUPS=("r25","r26_no_anarchy","r26")
SCENARIOS=("iid","cold_start_good","barren","late_lift","terminal_lift","blocked","crisis","false_alarm","unknown","replay")
PRICES=(F(1,2),F(3,4))
N=8;BUDGET=80;HORIZON=56

def environment(seed,scenario):
    rows,pivot=old_environment(seed,scenario if scenario not in ("crisis","false_alarm","unknown","replay") else "iid")
    result=[]
    for t,(obs,outcomes,signals) in enumerate(rows):
        events={}
        for i,p in enumerate(NAMES):
            state="FLOW";verified=True;receipt=digest([seed,scenario,t,p])
            if scenario=="crisis" and i==0 and 10<=t<35:
                state="CRITICAL"
            if scenario=="false_alarm" and i==0:
                state="CRITICAL";verified=False
            if scenario=="unknown":state="UNKNOWN"
            if scenario=="replay" and i==0 and t>=1:
                state="CRITICAL";receipt=digest([seed,scenario,0,p])
            events[p]=dict(state=state,verified=verified,receipt=receipt)
        result.append((obs,outcomes,events))
    return result

def trial(rows,group,price):
    ledger=dict(schema="janus.rowan.resource.v1",paid_budget_microusd=0,remaining={p:BUDGET for p in NAMES},reservations={})
    hist=[];probes=[];trace=[];s=Snapshot();spent=useful=probe_cost=crisis_actions=false_blocks=0
    first=None
    for t,(obs,outcomes,events) in enumerate(rows):
        stop=t>=HORIZON
        if stop:trace.append(dict(epoch=t,mode="STOP"));continue
        s,a,restricted=sense(s,t,events)
        if group=="r25":d,r=explore(t,obs,hist,BUDGET,spent,HORIZON,probes,price=price)
        else:d,r=curiosity(t,obs,hist,BUDGET,spent,HORIZON,probes,price=price,restricted=restricted if group=="r26" else ())
        if group=="r26":
            false_blocks+=sum(events[p]["state"]=="FLOW" or not events[p]["verified"] or events[p]["state"]=="UNKNOWN" for p in restricted)
        row=dict(epoch=t,mode=r["mode"],anarchy=a,restricted=restricted,policy=r,observation_sha256=digest(obs))
        if d:
            ledger=reserve_shadow(ledger,d,f"task-{t}",obs,r["cap"])
            spent+=d["cost"];u=sum(outcomes[d["provider"]][:d["size"]]);useful+=u
            if u and first is None:first=t
            crisis_actions+=int(d["provider"] in restricted)
            h=feedback(d,u,"FINALIZED" if u else "FAILED");hist.append(h);row["feedback"]=h
            if r["mode"]=="CURIOSITY":probes.append(h["receipt_sha256"]);probe_cost+=d["cost"]
        trace.append(row)
        assert spent<=envelope(t,HORIZON,BUDGET) and probe_cost<=12 and ledger["paid_budget_microusd"]==0
    return dict(useful=useful,cost=spent,net=float(useful-price*spent),probe_cost=probe_cost,zero_work=int(useful==0),crisis_actions=crisis_actions,false_blocks=false_blocks,debt=s.debt,first_useful=first,trace=trace)

def main():
    import sys
    revision=sys.argv[1];seed=secrets.randbits(128)
    seal=dict(seed=str(seed),revision=revision,groups=GROUPS,scenarios=SCENARIOS,n=N,prices=[str(p) for p in PRICES])
    seal["commitment"]=digest(seal);Path("flow-r26-seal.json").write_text(json.dumps(seal,sort_keys=True))
    print("SEED_COMMITMENT="+seal["commitment"],flush=True)
    rng=random.Random(seed);rows=[];keys=("useful","cost","net","probe_cost","zero_work","crisis_actions","false_blocks")
    summary={str(p):{g:{k:0 for k in keys} for g in GROUPS} for p in PRICES}
    by_scenario={str(p):{s:{g:{k:0 for k in keys} for g in GROUPS} for s in SCENARIOS} for p in PRICES}
    diffs={str(p):[] for p in PRICES}
    gates=dict(cold_start=True,barren=True,blocked=True,crisis_no_advice=True,flow_unknown_replay_immunity=True)
    for s in SCENARIOS:
        for _ in range(N):
            seed_i=rng.getrandbits(64);env=environment(seed_i,s)
            for p in PRICES:
                v={}
                for g in GROUPS:
                    a=trial(env,g,p);v[g]=a;rows.append(dict(scenario=s,seed=seed_i,price=str(p),group=g,**a))
                    for k in keys:
                        summary[str(p)][g][k]+=a[k];by_scenario[str(p)][s][g][k]+=a[k]
                a=v["r26"];diffs[str(p)].append(a["net"]-v["r25"]["net"])
                if s=="cold_start_good" and p==F(3,4):gates["cold_start"] &= a["first_useful"] is not None and a["first_useful"]<=4
                if s=="barren" and p==F(3,4):gates["barren"] &= a["cost"]<=12
                if s=="blocked":gates["blocked"] &= a["cost"]==0
                if s=="crisis":gates["crisis_no_advice"] &= a["crisis_actions"]==0 and a["debt"]>0
                if s in ("false_alarm","unknown","replay"):
                    gates["flow_unknown_replay_immunity"] &= a["debt"]==0 and a["false_blocks"]==0 and a["trace"]==v["r26_no_anarchy"]["trace"]
    # Both adaptive arms carry identical diagnostic ANARCHY report, but differ only in actual advisory restriction.
    br=random.Random(2601);paired={}
    for p,ds in diffs.items():
        boot=sorted(statistics.mean(br.choices(ds,k=len(ds))) for _ in range(1000))
        paired[p]=dict(mean=statistics.mean(ds),ci95_exploratory=[boot[25],boot[974]],n=len(ds))
    gates["primary_net_noninferiority"]=paired["1/2"]["ci95_exploratory"][0]>=-1
    result=dict(scope="POST_FREEZE_SYNTHETIC_NOT_INDEPENDENT",seed_commitment=seal["commitment"],runs=len(rows),summary=summary,by_scenario=by_scenario,paired=paired,gates=gates,rows=rows,admission="HOME_HOLD")
    Path("flow-r26-exam.json").write_text(json.dumps(result,sort_keys=True))
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","by_scenario")},sort_keys=True))
    print("HIGH_PRICE="+json.dumps(by_scenario["3/4"],sort_keys=True))
if __name__=="__main__":main()
