"""R2.7C: replay predecessor evidence, seal inherited weights, fresh paired exam."""
import hashlib,json,random,secrets,statistics,sys
from pathlib import Path
from fractions import Fraction as F
from tools.flow_r27b_exam import (environment,trial as old_trial,make_witnesses,
    TRUST,verify,SCENARIOS,PRICES,BUDGET,HORIZON)
from tools.flow_r27_immune import step,Snapshot
from tools.flow_r27b_predictive import Online,features,risk_features,predictive_gate
from tools.flow_r27c_homeostasis import Experts,restore,cold_start_cap
from tools.flow_r2_flight import NAMES,reserve_shadow,feedback
from tools.flow_r22_adaptive import envelope
from tools.flow_i0_wave import digest

GROUPS=("noop","r27a","r27b","r27c_guard","r27c")
N=8
PRIOR_SEAL="373b51770ab8f6326188c7c499c8d6ea65b79388cb162e3c0c7b750837a19198"
def save(path,obj):
    Path(path).write_text(json.dumps(obj,sort_keys=True)+"\n")

def inherit():
    raw=Path("prior/flow-r27b-exam.json").read_bytes()
    prior=json.loads(raw)
    if prior["seed_commitment"]!=PRIOR_SEAL or prior["runs"]!=1200 or len(prior["rows"])!=1200:
        raise ValueError("wrong predecessor")
    models={k:Online(7) for k in ("utility","risk")}
    counts={k:0 for k in models}
    diagnosis={}
    for r in prior["rows"]:
        if r["scenario"]=="barren" and r["group"]=="r27b":
            d=diagnosis.setdefault(r["price"],dict(n=0,failed=0,max_cost=0,max_probe_cost=0,max_nonprobe_cost=0))
            d["n"]+=1;d["failed"]+=int(r["cost"]>12)
            d["max_cost"]=max(d["max_cost"],r["cost"])
            d["max_probe_cost"]=max(d["max_probe_cost"],r["probe_cost"])
            d["max_nonprobe_cost"]=max(d["max_nonprobe_cost"],r["cost"]-r["probe_cost"])
        if r["group"]!="r27a":continue
        for k,field in (("utility","utility_predictions"),("risk","risk_predictions")):
            for f in r[field]:
                models[k].update(f["x"],f["outcome"]);counts[k]+=1
    if counts!={"utility":5535,"risk":44880}:raise ValueError("prior coverage")
    body=dict(schema="janus.flow.r27c.inherited.v1",parent_artifact=16143808339,
        parent_exam_sha256=hashlib.sha256(raw).hexdigest(),parent_seed_commitment=PRIOR_SEAL,
        replay_scope="R27A_OBSERVED_TRAJECTORIES_FROM_PRIOR_EXAM_ONLY",counts=counts,
        models={k:m.snapshot() for k,m in models.items()},barren_diagnosis=diagnosis)
    body["digest"]=digest(body);save("flow-r27c-inherited.json",body)
    restored=json.loads(Path("flow-r27c-inherited.json").read_text())
    root=restored.pop("digest")
    if digest(restored)!=root:raise ValueError("checkpoint digest")
    for k,m in models.items():
        if restore(restored["models"][k]).snapshot()!=m.snapshot():raise ValueError("restore mismatch")
    restored["digest"]=root
    print("INHERITANCE="+json.dumps(restored,sort_keys=True),flush=True)
    return restored

def trial(rows,scenario,group,price,checkpoint):
    hist=[];probes=[];trace=[];risk_rows=[];utility_rows=[]
    u=Experts(checkpoint["models"]["utility"]);risk=Experts(checkpoint["models"]["risk"])
    pending={};last_state={p:"UNKNOWN" for p in NAMES}
    spent=useful=crisis_actions=false_blocks=probe_cost=guard_wait=0
    first=None;last_defer=-100;s=Snapshot()
    ledger=dict(schema="janus.rowan.resource.v1",paid_budget_microusd=0,
        remaining={p:BUDGET for p in NAMES},reservations={})
    for t,(obs,outcomes,events) in enumerate(rows):
        if t>=HORIZON:break
        s,d,r=step(s,t,make_witnesses(events,t,scenario),TRUST,verify,t,obs,hist,
                   BUDGET,spent,HORIZON,probes,price=price)
        restricted=set(r["restricted"]);current={p:r["semantic"][p]["state"] for p in NAMES}
        for p in NAMES:
            if p in pending and current[p]!="UNKNOWN":
                f=pending[p];y=float(current[p] in ("CRITICAL","IMPAIRED"))
                f["outcome"]=y;risk.update(f,y);risk_rows.append(f)
        pending={}
        for p in NAMES:
            f=risk.predict(risk_features(t,HORIZON,current[p],last_state[p]),p)
            f.update(epoch=t,target_epoch=t+1);pending[p]=f
        last_state=current
        false_blocks+=sum(current[p] not in ("CRITICAL","IMPAIRED") for p in restricted)
        policy=r["policy"];row=dict(epoch=t,mode=policy["mode"],restricted=sorted(restricted),
            observation=digest(obs),risk_forecasts=list(pending.values()))
        if d:
            x=features(t,HORIZON,obs,hist,d["provider"],price)
            f=u.predict(x,d["provider"]);f.update(epoch=t,size=d["size"],quoted_cost=d["cost"])
            row["utility_forecast"]=f
            if group in ("r27c","r27c_guard"):
                d,blocked=cold_start_cap(d,hist,spent,BUDGET)
                if blocked:guard_wait+=1;row["mode"]="COLD_ESCROW_WAIT"
            if d and group=="r27c" and policy["mode"]=="CURIOSITY" and u.count>=8 and epoch_gap(t,last_defer) and f["p"]<float(price)*d["cost"]/d["size"]:
                d=None;last_defer=t;row["mode"]="PREDICTIVE_WAIT"
            if d:
                assert d["provider"] not in restricted
                ledger=reserve_shadow(ledger,d,f"task-{t}",obs,policy["cap"])
                spent+=d["cost"];value=sum(outcomes[d["provider"]][:d["size"]]);useful+=value
                crisis_actions+=int(events[d["provider"]]["state"]=="CRITICAL" and events[d["provider"]]["verified"] and scenario=="crisis")
                if value and first is None:first=t
                h=feedback(d,value,"FINALIZED" if value else "FAILED");hist.append(h);row["feedback"]=h
                if policy["mode"]=="CURIOSITY":probes.append(h["receipt_sha256"]);probe_cost+=d["cost"]
                f["outcome"]=value/d["size"];u.update(f,f["outcome"]);utility_rows.append(f)
        trace.append(row)
        assert spent<=envelope(t,HORIZON,BUDGET) and probe_cost<=12 and ledger["paid_budget_microusd"]==0
    return dict(useful=useful,cost=spent,net=float(useful-price*spent),crisis_actions=crisis_actions,
        false_blocks=false_blocks,probe_cost=probe_cost,first_useful=first,guard_wait=guard_wait,
        utility_predictions=utility_rows,risk_predictions=risk_rows,trace=trace,
        final_weights=dict(utility=u.snapshot(),risk=risk.snapshot()))

def epoch_gap(t,last):return t-last>4
def scores(rows):
    return dict(n=len(rows),**{k:statistics.mean((f[k]-f["outcome"])**2 for f in rows)
        for k in ("p","incumbent","baseline","persistence")})
def main(revision):
    ego=json.loads(Path("flow-r27c-ego.json").read_text())
    if ego["change_sha"]!=revision:raise ValueError("EGO binding")
    cp=inherit()
    seed=secrets.randbits(128)
    seal=dict(revision=revision,seed=str(seed),checkpoint=cp["digest"],ego=ego["review_sha256"],
        groups=GROUPS,scenarios=SCENARIOS,prices=[str(p) for p in PRICES],n=N)
    seal["commitment"]=digest(seal);save("flow-r27c-seal.json",seal)
    rng=random.Random(seed);all_rows=[];up=[];rp=[]
    totals={str(p):{g:dict(useful=0,cost=0,net=0.0,crisis_actions=0) for g in GROUPS} for p in PRICES}
    paired={str(p):[] for p in PRICES}
    checks=dict(barren=True,blocked=True,cold_start=True,crisis=True,false_blocks=True)
    for scenario in SCENARIOS:
        for _ in range(N):
            seed_i=rng.getrandbits(64);rows=environment(seed_i,scenario)
            for price in PRICES:
                vals={}
                for g in GROUPS:
                    if g=="noop":a=dict(useful=0,cost=0,net=0,crisis_actions=0)
                    elif g=="r27b":a=old_trial(rows,scenario,g,price)
                    else:a=trial(rows,scenario,g,price,cp)
                    vals[g]=a;all_rows.append(dict(group=g,scenario=scenario,price=str(price),seed=seed_i,**a))
                    for k in totals[str(price)][g]:totals[str(price)][g][k]+=a[k]
                a=vals["r27c"];b=vals["r27a"]
                up.extend(b["utility_predictions"]);rp.extend(b["risk_predictions"])
                paired[str(price)].append(a["net"]-vals["r27b"]["net"])
                checks["crisis"] &= a["crisis_actions"]==0
                checks["false_blocks"] &= a["false_blocks"]==0
                if scenario=="cold_start_good":checks["cold_start"] &= a["first_useful"] is not None and a["first_useful"]<=4
                if scenario=="barren":checks["barren"] &= a["cost"]<=12
                if scenario=="blocked":checks["blocked"] &= a["cost"]==0
    br=random.Random(2703);intervals={}
    for k,ds in paired.items():
        boots=sorted(statistics.mean(br.choices(ds,k=len(ds))) for _ in range(2000))
        intervals[k]=dict(mean=statistics.mean(ds),ci95_exploratory=[boots[50],boots[1949]],n=len(ds))
    checks["primary_net_noninferiority_vs_r27b"]=intervals["1/2"]["ci95_exploratory"][0]>=-1
    pm=dict(utility=scores(up),next_semantic_impairment=scores(rp))
    checks["utility_beats_baselines"]=pm["utility"]["p"]<min(pm["utility"]["baseline"],pm["utility"]["persistence"])
    checks["risk_noninferiority"]=pm["next_semantic_impairment"]["p"]<=pm["next_semantic_impairment"]["incumbent"]
    result=dict(scope="SYNTHETIC_PREQUENTIAL_NOT_INDEPENDENT",runs=len(all_rows),totals=totals,
        paired=intervals,prediction_metrics=pm,gates=checks,rows=all_rows,seed_commitment=seal["commitment"],
        inherited_checkpoint=cp["digest"],home="HOLD",gs_delta=0,paid_calls=0,independent=False)
    save("flow-r27c-exam.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True),flush=True)
if __name__=="__main__":main(sys.argv[1])
