"""Paired synthetic R2.7B exam. Forecasts precede observed feedback.
Same-runner custody; no live inference or native admission.
"""
import hashlib,hmac,json,random,secrets,statistics,sys
from pathlib import Path
from fractions import Fraction as F
from tools.flow_r27_immune import step,Snapshot
from tools.flow_r27b_predictive import Online,features,risk_features,predictive_gate
from tools.flow_r26_exam import environment,trial as prior_trial,SCENARIOS,BUDGET,HORIZON
from tools.flow_r2_flight import NAMES,reserve_shadow,feedback
from tools.flow_r22_adaptive import envelope
from tools.flow_i0_wave import digest
from anarchy_r11_journal import canonical

GROUPS=("noop","r25","r26","r27a","r27b")
PRICES=(F(1,4),F(1,2),F(3,4))
N=8
KEYS={"a":b"fixture-a","b":b"fixture-b","mirror":b"fixture-mirror"}
TRUST={"a":"g1","b":"g2","mirror":"g1"}
def sign(s,raw):return hmac.new(KEYS[s],raw,hashlib.sha256).hexdigest()
def verify(s,raw,sig):return hmac.compare_digest(sign(s,raw),sig)
def witness(s,p,t,state,valid=True):
    payload=dict(source=s,organ=p,epoch=str(t),state=state,observed_at=t,**{"class":"SYNTHETIC_ONLY"})
    return dict(payload=payload,proof=sign(s,canonical(payload).encode()) if valid else "invalid")

def make_witnesses(events,t,scenario):
    out={}
    for p,e in events.items():
        epoch=0 if scenario=="replay" and p==NAMES[0] and t>=1 else t
        out[p]=[witness(s,p,epoch,e["state"],e["verified"]) for s in ("a","b")]
    return out

def prediction_row(x,model):
    return dict(x=x,p=model.predict(x),baseline=model.baseline(),persistence=model.persistence())

def resolve(row,model,y):
    row["outcome"]=y
    model.update(row["x"],y)

def trial(rows,scenario,group,price):
    hist=[];probes=[];trace=[];risk_rows=[];utility_rows=[]
    u=Online(7);risk=Online(7);pending={};last_state={p:"UNKNOWN" for p in NAMES}
    spent=useful=crisis_actions=false_blocks=probe_cost=0
    first=None;last_defer=-100;s=Snapshot()
    ledger=dict(schema="janus.rowan.resource.v1",paid_budget_microusd=0,
        remaining={p:BUDGET for p in NAMES},reservations={})
    for t,(obs,outcomes,events) in enumerate(rows):
        if t>=HORIZON:break
        ws=make_witnesses(events,t,scenario)
        s,d,r=step(s,t,ws,TRUST,verify,t,obs,hist,BUDGET,spent,HORIZON,probes,price=price)
        restricted=set(r["restricted"])
        current={p:r["semantic"][p]["state"] for p in NAMES}
        # Resolve forecasts from the previous epoch only, after receiving current observation.
        for p in NAMES:
            if p in pending and current[p]!="UNKNOWN":
                row=pending[p]
                resolve(row,risk,float(current[p] in ("CRITICAL","IMPAIRED")))
                risk_rows.append(row)
        pending={}
        for p in NAMES:
            row=prediction_row(risk_features(t,HORIZON,current[p],last_state[p]),risk)
            row.update(epoch=t,target_epoch=t+1,provider=p)
            pending[p]=row
        last_state=current
        false_blocks+=sum(current[p] not in ("CRITICAL","IMPAIRED") for p in restricted)
        policy=r["policy"]
        row=dict(epoch=t,restricted=sorted(restricted),mode=policy["mode"],
                 observation=digest(obs),risk_forecasts=list(pending.values()))
        if d:
            x=features(t,HORIZON,obs,hist,d["provider"],price)
            forecast=prediction_row(x,u)
            forecast.update(epoch=t,provider=d["provider"],size=d["size"],quoted_cost=d["cost"])
            row["utility_forecast"]=forecast
            if group=="r27b":
                d,defer=predictive_gate(d,policy,u,x,price,t,last_defer)
                if defer:last_defer=t;row["mode"]="PREDICTIVE_WAIT"
            if d:
                assert d["provider"] not in restricted
                ledger=reserve_shadow(ledger,d,f"task-{t}",obs,policy["cap"])
                spent+=d["cost"];value=sum(outcomes[d["provider"]][:d["size"]]);useful+=value
                crisis_actions+=int(events[d["provider"]]["state"]=="CRITICAL" and events[d["provider"]]["verified"] and scenario=="crisis")
                if value and first is None:first=t
                h=feedback(d,value,"FINALIZED" if value else "FAILED");hist.append(h);row["feedback"]=h
                if policy["mode"]=="CURIOSITY":probes.append(h["receipt_sha256"]);probe_cost+=d["cost"]
                resolve(forecast,u,value/d["size"]);utility_rows.append(forecast)
        trace.append(row)
        assert spent<=envelope(t,HORIZON,BUDGET) and probe_cost<=12 and ledger["paid_budget_microusd"]==0
    return dict(useful=useful,cost=spent,net=float(useful-price*spent),crisis_actions=crisis_actions,
        false_blocks=false_blocks,probe_cost=probe_cost,first_useful=first,
        utility_predictions=utility_rows,risk_predictions=risk_rows,
        final_weights={"utility":u.snapshot(),"risk":risk.snapshot()},trace=trace)

def metrics(rows):
    n=len(rows)
    return dict(n=n,**{k:sum((r[k]-r["outcome"])**2 for r in rows)/n if n else None
                       for k in ("p","baseline","persistence")})

def main(revision):
    # EGO pre-review and numeric forecast are prerequisites, not independent ratification.
    ego=json.loads(Path("flow-r27b-ego.json").read_text())
    pre=json.loads(Path("flow-r27b-forecast.json").read_text())
    if ego["change_sha"]!=revision or pre["revision"]!=revision:raise ValueError("preflight binding")
    seed=secrets.randbits(128)
    seal=dict(revision=revision,seed=str(seed),groups=GROUPS,scenarios=SCENARIOS,
        prices=[str(x) for x in PRICES],n=N,ego=ego["review_sha256"],forecast=digest(pre))
    seal["commitment"]=digest(seal)
    Path("flow-r27b-seal.json").write_text(json.dumps(seal,sort_keys=True))
    rng=random.Random(seed);all_rows=[];checks=dict(crisis=True,false_blocks=True,cold_start=True,barren=True,blocked=True)
    totals={str(p):{g:dict(useful=0,cost=0,net=0.0,crisis_actions=0) for g in GROUPS} for p in PRICES}
    paired={str(p):[] for p in PRICES};up=[];rp=[]
    for scenario in SCENARIOS:
        for _ in range(N):
            seed_i=rng.getrandbits(64);rows=environment(seed_i,scenario)
            for price in PRICES:
                vals={}
                for g in GROUPS:
                    if g=="noop":a=dict(useful=0,cost=0,net=0,crisis_actions=0)
                    elif g in ("r25","r26"):a=prior_trial(rows,g,price)
                    else:a=trial(rows,scenario,g,price)
                    vals[g]=a
                    all_rows.append(dict(group=g,scenario=scenario,price=str(price),seed=seed_i,**a))
                    for k in totals[str(price)][g]:totals[str(price)][g][k]+=a[k]
                a=vals["r27b"];b=vals["r27a"]
                paired[str(price)].append(a["net"]-b["net"])
                # Score all predictor arms on R2.7A's identical observed trajectory, not selected R2.7B actions.
                up.extend(b["utility_predictions"]);rp.extend(b["risk_predictions"])
                checks["crisis"] &= a["crisis_actions"]==0
                checks["false_blocks"] &= a["false_blocks"]==0
                if scenario=="cold_start_good":checks["cold_start"] &= a["first_useful"] is not None and a["first_useful"]<=4
                if scenario=="barren":checks["barren"] &= a["cost"]<=12
                if scenario=="blocked":checks["blocked"] &= a["cost"]==0
    br=random.Random(2702);intervals={}
    for k,ds in paired.items():
        boots=sorted(statistics.mean(br.choices(ds,k=len(ds))) for _ in range(2000))
        intervals[k]=dict(mean=statistics.mean(ds),ci95_exploratory=[boots[50],boots[1949]],n=len(ds))
    checks["primary_net_noninferiority_vs_r27a"]=intervals["1/2"]["ci95_exploratory"][0]>=-1
    pm={"utility":metrics(up),"next_semantic_impairment":metrics(rp)}
    for k,v in pm.items():checks[k+"_beats_both_baselines"]=v["n"]>0 and v["p"]<min(v["baseline"],v["persistence"])
    result=dict(scope="SYNTHETIC_PREQUENTIAL_NOT_INDEPENDENT",runs=len(all_rows),totals=totals,
        paired=intervals,prediction_metrics=pm,gates=checks,rows=all_rows,seed_commitment=seal["commitment"],
        paid_calls=0,gs_delta=0,home="HOLD",independent=False)
    Path("flow-r27b-exam.json").write_text(json.dumps(result,sort_keys=True))
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True),flush=True)
if __name__=="__main__":main(sys.argv[1])
