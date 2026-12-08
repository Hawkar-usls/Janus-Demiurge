"""R1.5B: independent calibration and reference-preserving adaptive curiosity.
Reuses exact R15A environment and trained parent heads. New development,
selection and final world seeds. No actual provider/organ authority."""
import argparse,collections,copy,math,random,time
from pathlib import Path
import json
import intellectual_curiosity_r15a as base
PARENT="9b955c7357e15ff7885c16220e2fea0ba5b0a3be7e0ed48189ff68bb38f555e4"
TRAIN=tuple(range(150700,150732));CAL=tuple(range(150800,150832));TEST=tuple(range(150900,150932))
HEADS=("ig","utility","verified","cost")
ARMS=base.ARMS+("reference_curiosity","adaptive_curiosity")
def read(p):return json.loads(p.read_text())
def truth(q,y):
    return {"ig":y["gain"],"utility":y["utility"],"verified":float(y["verified"]),"cost":y["cost"]}
def reference(q):
    return {"ig":q["ig"],"utility":0.,"verified":q["quality"],"cost":q["cost"]+.5}
def features(q):return q["features"]
def rollout(seeds):
    data=[]
    for seed in seeds:
        s=base.world(seed);st=base.initial(s);r=random.Random(seed+1);budget=base.BUDGET
        while True:
            opts=list(base.choices(s,st,budget))
            if not opts:break
            q=r.choice(opts);y=base.settle(s,st,q);budget-=y["cost"];data.append((q,y))
    return data
def candidate(w,q):
    f=features(q)
    v=[base.sigmoid(sum(a*b for a,b in zip(row,f))) for row in w]
    # Independently learned heads in the same coordinate system as R15A.
    return {"ig":4*v[0],"utility":v[1],"verified":v[2],"cost":1+3*v[3]}
def losses(data,predict):
    rr={k:[] for k in HEADS}
    for q,y in data:
        p=predict(q);t=truth(q,y)
        for k in HEADS:
            if k in ("ig","utility") and not y["verified"]:continue
            rr[k].append((p[k]-t[k])**2 if k=="verified" else abs(p[k]-t[k]))
    return {k:{"loss":sum(v)/len(v),"n":len(v)} for k,v in rr.items()}
def train_heads(parent,data):
    w=copy.deepcopy(parent);traces={};r=random.Random(150711)
    for k,name in enumerate(HEADS):
        valid=[(q,y) for q,y in data if name not in ("ig","utility") or y["verified"]]
        for step in range(1200):
            q,y=r.choice(valid);x=features(q);t=truth(q,y)[name]
            t=t/4 if name=="ig" else (t-1)/3 if name=="cost" else t
            p=base.sigmoid(sum(a*b for a,b in zip(w[k],x)))
            # BCE for verified; smooth bounded regression for other heads.
            e=t-p
            for j,z in enumerate(x):w[k][j]+=(.025 if name=="verified" else .035)*e*z
        traces[name]={"steps":1200,"training_rows":len(valid),"changed":w[k]!=parent[k]}
    return w,traces
def select(q,w,chosen):
    p=candidate(w,q);ref=reference(q)
    return {k:p[k] if chosen[k]=="candidate" else ref[k] for k in HEADS}
def episode(seed,arm,parent,w,chosen):
    if arm in base.ARMS:
        return base.episode(seed,arm,parent)
    start=time.process_time_ns();s=base.world(seed);st=base.initial(s);budget=base.BUDGET;events=[];last=None
    before=[base.acc(x["weights"],y["eval"]) for x,y in zip(st,s)]
    initial_hash=base.digest([x["weights"] for x in st])
    # Reference utility uses public current diagnostic gap and demand, not
    # the zero point-prediction baseline (zero would tie every question).
    # This is an explicit heuristic, not a predicted measured accuracy gain.
    while True:
        opts=list(base.choices(s,st,budget))
        if not opts:break
        def parts(q):
            p=reference(q) if arm=="reference_curiosity" else select(q,w,chosen)
            effective_utility=p["utility"] if arm=="adaptive_curiosity" and chosen["utility"]=="candidate" else q["gap"]*q["demand"]
            return p,effective_utility
        def score(q):
            p,u=parts(q);return p["ig"]*u*p["verified"]/(.1+p["cost"])
        q=max(opts,key=lambda q:(score(q),-q["skill"],-q["query"]))
        p,u=parts(q)
        pre={"seq":len(events),"previous":last,"query":q,"prediction":p,"effective_utility":u,"budget_before":budget,"state_sha256":base.digest(st)}
        pre["sha256"]=base.digest(pre);y=base.settle(s,st,q);budget-=y["cost"];assert budget>=0
        ev={"precommit":pre,"outcome":y,"budget_after":budget,"state_after_sha256":base.digest(st)};ev["sha256"]=base.digest(ev);events.append(ev);last=ev["sha256"]
    after=[base.acc(x["weights"],y["eval"]) for x,y in zip(st,s)]
    return {"seed":seed,"arm":arm,"acquired":sum(a<.875 and b>=.875 for a,b in zip(before,after)),"lost":sum(a>=.875 and b<.875 for a,b in zip(before,after)),"before":before,"after":after,"weighted_gain":sum((b-a)*z["demand"] for a,b,z in zip(before,after,s)),"mean_gain":sum(b-a for a,b in zip(before,after))/base.N,"spent":base.BUDGET-budget,"verified":sum(e["outcome"]["verified"] for e in events),"queries":len(events),"cpu_ns":time.process_time_ns()-start,"initial_weight_sha256":initial_hash,"final_weight_sha256":base.digest([x["weights"] for x in st]),"weights":[x["weights"] for x in st],"events":events,"final_receipt":last}
def verify(row):
    last=None;budget=base.BUDGET;seen=set()
    for i,ev in enumerate(row["events"]):
        p=ev["precommit"];q=p["query"];key=(q["skill"],q["query"])
        if p["seq"]!=i or p["previous"]!=last or key in seen or p["budget_before"]!=budget:return False
        if base.digest({k:v for k,v in p.items() if k!="sha256"})!=p["sha256"] or base.digest({k:v for k,v in ev.items() if k!="sha256"})!=ev["sha256"]:return False
        y=ev["outcome"];budget-=y["cost"]
        if budget!=ev["budget_after"] or budget<0:return False
        if not y["verified"] and (y["label"] is not None or y["gain"]!=0 or y["utility"]!=0):return False
        last=ev["sha256"];seen.add(key)
    return last==row["final_receipt"] and base.BUDGET-budget==row["spent"]
def main(a):
    start=time.monotonic();out=a.out;out.mkdir(parents=True,exist_ok=True)
    parent=read(a.parent/"predictor-weights.json");rep=read(a.parent/"report.json")
    assert base.digest(parent)==PARENT==rep["predictor_sha256"] and rep["status"]=="SHADOW_FAIL"
    assert len(set(TRAIN+CAL+TEST+base.TRAIN+base.TEST))==len(TRAIN+CAL+TEST+base.TRAIN+base.TEST)
    d=rollout(TRAIN);c=rollout(CAL);w,trace=train_heads(parent,d)
    cal_ref=losses(c,reference);cal_parent=losses(c,lambda q:base.predict(parent,q));cal_candidate=losses(c,lambda q:candidate(w,q))
    # Candidate must beat both reference and parent on calibration, not test.
    chosen={k:"candidate" if cal_candidate[k]["loss"]+1e-9<min(cal_ref[k]["loss"],cal_parent[k]["loss"]) else "reference" for k in HEADS}
    base.write(out/"protocol.json",{"train":TRAIN,"calibration":CAL,"test":TEST,"head_steps":1200,"arms":ARMS,"budget":base.BUDGET,"parent_sha256":PARENT,"selection":chosen,"calibration_gate":"strictly beat both parent and reference on calibration; test cannot change routing","utility":"diagnostic improvement proxy; reference policy uses gap*demand, not a learned forecast","scope":"bounded simulated tasks; no native organ training"})
    base.write(out/"candidate-weights.json",w);base.write(out/"parent-weights.json",parent)
    # Independent test on the same query opportunities for all predictors.
    t=rollout(TEST);forecasts={"reference":losses(t,reference),"parent":losses(t,lambda q:base.predict(parent,q)),"candidate":losses(t,lambda q:candidate(w,q)),"selected":losses(t,lambda q:select(q,w,chosen))}
    rows=[]
    for seed in TEST:
        for arm in ARMS:rows.append(episode(seed,arm,parent,w,chosen))
        rr=rows[-len(ARMS):];assert len({x["initial_weight_sha256"] for x in rr})==1
        print("ADAPTIVE_WORLD "+json.dumps({"seed":seed,"arms":{x["arm"]:{k:x[k] for k in ("acquired","lost","weighted_gain","spent")} for x in rr}}),flush=True)
    assert all(verify(x) for x in rows)
    bad=copy.deepcopy(rows[0]);bad["events"][0]["outcome"]["cost"]+=1;assert not verify(bad)
    summary={}
    for arm in ARMS:
        rr=[x for x in rows if x["arm"]==arm];ac=sum(x["acquired"] for x in rr);lost=sum(x["lost"] for x in rr);spent=sum(x["spent"] for x in rr)
        summary[arm]={"worlds":len(rr),"acquired":ac,"lost":lost,"net":ac-lost,"spent":spent,"acquired_per_unit":ac/spent,"net_per_unit":(ac-lost)/spent,"weighted_gain":sum(x["weighted_gain"] for x in rr),"mean_gain":sum(x["mean_gain"] for x in rr)/len(rr),"cpu_ns":sum(x["cpu_ns"] for x in rr),"queries":sum(x["queries"] for x in rr),"verified":sum(x["verified"] for x in rr)}
    x=summary["adaptive_curiosity"];ctrl=[summary[k] for k in ARMS if k!="adaptive_curiosity"]
    checks={"parent_preserved":base.digest(parent)==PARENT,"all_heads_trained":all(v["changed"] for v in trace.values()),"receipt_and_budget":True,"forecast_nonregression":all(forecasts["selected"][k]["loss"]<=forecasts["reference"][k]["loss"]+1e-12 for k in HEADS),"nontrivial_forecast_gain":any(chosen[k]=="candidate" and forecasts["selected"][k]["loss"]<forecasts["reference"][k]["loss"] for k in HEADS),"acquisition_efficiency":x["acquired_per_unit"]>max(v["acquired_per_unit"] for v in ctrl),"weighted_gain":x["weighted_gain"]>max(v["weighted_gain"] for v in ctrl),"retention":x["lost"]<=min(v["lost"] for v in ctrl)}
    report={"status":"BOUNDED_ADAPTIVE_PASS" if all(checks.values()) else "SHADOW_FAIL","checks":checks,"calibration":{"reference":cal_ref,"parent":cal_parent,"candidate":cal_candidate},"forecast_test":forecasts,"selected_heads":chosen,"head_training":trace,"training_rows":len(d),"calibration_rows":len(c),"forecast_test_rows":len(t),"summary":summary,"sessions":len(rows),"parent_sha256":PARENT,"candidate_sha256":base.digest(w),"wall_seconds":time.monotonic()-start,"gs_delta":0,"home":"HOLD","scope":"Independent synthetic worlds and actual small neuron updates; existing verified cost and probability priors retained when calibration fails; exact entropy is reference expected gain; no original native AKINATOR/TACHYON, actual FLOW/ANARCHY/BEATMAKER integration or independent custody. Budget abstract, CPU measured. No learned ability to discover unknown-unknowns."}
    base.write(out/"rows.json",rows);base.write(out/"report.json",report);print("ADAPTIVE_CURIOSITY_RESULT "+json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parent",required=True,type=Path);p.add_argument("--out",required=True,type=Path);main(p.parse_args())
