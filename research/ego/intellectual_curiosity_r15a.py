"""R1.5A curiosity pilot: controlled synthetic learning benchmark.
No live organs, external calls, provider credentials or production updates.
Five matched policies, actual small neural skill weights, separate train,
diagnosis and unseen evaluation inputs. Abstract budget is not real credits."""
import argparse,copy,hashlib,json,math,random,time
from pathlib import Path
D=6
N=6
BUDGET=32
ARMS=("random","reactive","information_gain","predictive","curiosity")
TRAIN=tuple(range(150500,150532))
TEST=tuple(range(150600,150632))
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
def sigmoid(z):return 1/(1+math.exp(-max(-35,min(35,z))))
def vec(i):return tuple(1 if i&(1<<j) else -1 for j in range(D))
def label(w,x):return int(sum(a*b for a,b in zip(w[:D],x))+w[D]>=0)
def probability(w,x):return sigmoid(sum(a*b for a,b in zip(w[:D],x))+w[D])
def acc(w,rows):return sum(int(probability(w,x)>=.5)==y for x,y in rows)/len(rows)
def entropy(p):return -sum(z*math.log2(z) for z in (p,1-p) if z>0)
def fit(w,rows,steps=12):
    w=list(w)
    for _ in range(steps):
        for x,y in rows:
            e=y-probability(w,x)
            for i,z in enumerate(x+(1,)):w[i]+=.18*e*z
    return w
def world(seed):
    r=random.Random(seed);skills=[]
    for i in range(N):
        rules=[]
        while len(rules)<12:
            w=tuple(r.choice((-2,-1,1,2)) for _ in range(D))+(r.choice((-1,0,1)),)
            signature=tuple(label(w,vec(j)) for j in range(64))
            if signature not in [x[1] for x in rules]:rules.append((w,signature))
        truth=r.randrange(len(rules));ids=list(range(64));r.shuffle(ids)
        pool,diag,evals=ids[:32],ids[32:48],ids[48:]
        assert not (set(pool)&set(diag) or set(pool)&set(evals) or set(diag)&set(evals))
        # Public demand, response quality and cost estimates; actual outcomes
        # are fixed by seed and query ID, independent of selection policy.
        demand=r.choice((.3,.6,1.));quality=r.choice((.55,.75,.95));cost=r.choice((1,2,3))
        responses={j:{"label":label(rules[truth][0],vec(j)),"verified":r.random()<quality,"cost":cost+r.randrange(2)} for j in pool}
        skills.append({"rules":[x[0] for x in rules],"truth":truth,"pool":pool,"diag":[(vec(j),label(rules[truth][0],vec(j))) for j in diag],"eval":[(vec(j),label(rules[truth][0],vec(j))) for j in evals],"demand":demand,"quality":quality,"cost":cost,"responses":responses,"initial":[r.uniform(-.15,.15) for _ in range(D+1)]})
    return skills
def initial(skills):
    return [{"weights":s["initial"][:],"hyp":list(range(len(s["rules"]))),"asked":[],"examples":[]} for s in skills]
def choices(skills,state,budget):
    for i,(s,st) in enumerate(zip(skills,state)):
        gap=1-acc(st["weights"],s["diag"])
        if s["cost"]+1>budget:continue
        for j in s["pool"]:
            if j in st["asked"]:continue
            x=vec(j);p=sum(label(s["rules"][k],x) for k in st["hyp"])/len(st["hyp"])
            ig=entropy(p)
            features=[1.,ig,gap,s["demand"],s["quality"],s["cost"]/4.,len(st["examples"])/32.,abs(probability(st["weights"],x)-.5)*2,ig*gap,gap*s["demand"]]
            yield {"skill":i,"query":j,"ig":ig,"gap":gap,"demand":s["demand"],"quality":s["quality"],"cost":s["cost"],"features":features}
def settle(skills,state,q):
    i,j=q["skill"],q["query"];s=skills[i];st=state[i];r=s["responses"][j];before=copy.deepcopy(st);st["asked"].append(j)
    pre=acc(st["weights"],s["diag"]);g=0.;u=0.
    if r["verified"]:
        nxt=[k for k in st["hyp"] if label(s["rules"][k],vec(j))==r["label"]]
        assert nxt and s["truth"] in nxt
        g=math.log2(len(st["hyp"])/len(nxt));st["hyp"]=nxt
        st["examples"].append((vec(j),r["label"]));st["weights"]=fit(st["weights"],st["examples"])
        u=max(0.,acc(st["weights"],s["diag"])-pre)*s["demand"]
    else:
        assert all(st[k]==before[k] for k in ("weights","hyp","examples"))
    return {"verified":r["verified"],"gain":g,"utility":u,"cost":r["cost"],"label":r["label"] if r["verified"] else None}
# New predictor trained on distinct development worlds only, not original
# TACHYON weights. All output heads are bounded; outcomes only after query.
def predict(weights,q):
    v=[sigmoid(sum(a*b for a,b in zip(w,q["features"]))) for w in weights]
    return {"ig":v[0]*4,"utility":v[1],"verified":v[2],"cost":1+3*v[3]}
def train_predictor():
    data=[]
    for seed in TRAIN:
        s=world(seed);st=initial(s);r=random.Random(seed+1);budget=BUDGET
        while True:
            opts=list(choices(s,st,budget))
            if not opts:break
            q=r.choice(opts);y=settle(s,st,q);budget-=y["cost"];data.append((q["features"],y))
    w=[[0.]*len(data[0][0]) for _ in range(4)];r=random.Random(150501)
    for _ in range(1600):
        x,y=r.choice(data);targets=[min(1.,y["gain"]/4),y["utility"],float(y["verified"]),(y["cost"]-1)/3]
        for k,t in enumerate(targets):
            if k<2 and not y["verified"]:continue
            p=sigmoid(sum(a*b for a,b in zip(w[k],x)))
            for j,z in enumerate(x):w[k][j]+=.04*(t-p)*z
    return w,len(data)
def episode(seed,arm,weights):
    start=time.process_time_ns();s=world(seed);st=initial(s);r=random.Random(seed+2)
    before=[acc(x["weights"],y["eval"]) for x,y in zip(st,s)]
    initial_hash=digest([x["weights"] for x in st]);budget=BUDGET;events=[];last=None
    while True:
        opts=list(choices(s,st,budget))
        if not opts:break
        # All policies have access to identical public diagnostics. Only
        # curiosity combines all factors and weights the current knowledge gap.
        if arm=="random":q=r.choice(opts)
        elif arm=="reactive":q=max(opts,key=lambda x:(x["demand"],-x["skill"],x["ig"],-x["query"]))
        elif arm=="information_gain":q=max(opts,key=lambda x:(x["ig"],-x["skill"],-x["query"]))
        else:
            def score(x):
                p=predict(weights,x)
                if arm=="predictive":return p["utility"]/(.1+p["cost"])
                return p["ig"]*p["utility"]*p["verified"]*x["gap"]/(.1+p["cost"])
            q=max(opts,key=lambda x:(score(x),-x["skill"],-x["query"]))
        p=predict(weights,q)
        # Receipt binds the prediction to the state before any hidden label.
        pre={"seq":len(events),"previous":last,"query":q,"prediction":p,"budget_before":budget,"state_sha256":digest(st)}
        pre["sha256"]=digest(pre)
        y=settle(s,st,q);budget-=y["cost"];assert budget>=0
        ev={"precommit":pre,"outcome":y,"budget_after":budget,"state_after_sha256":digest(st)};ev["sha256"]=digest(ev);last=ev["sha256"];events.append(ev)
    after=[acc(x["weights"],y["eval"]) for x,y in zip(st,s)]
    # Acquisition threshold declared in advance; do not count already
    # competent skills or unverified labels as new skills.
    acquired=sum(a<.875 and b>=.875 for a,b in zip(before,after))
    lost=sum(a>=.875 and b<.875 for a,b in zip(before,after))
    spent=BUDGET-budget
    return {"seed":seed,"arm":arm,"acquired":acquired,"lost":lost,"before":before,"after":after,"weighted_gain":sum((b-a)*z["demand"] for a,b,z in zip(before,after,s)),"mean_gain":sum(b-a for a,b in zip(before,after))/N,"spent":spent,"verified":sum(e["outcome"]["verified"] for e in events),"queries":len(events),"gain_bits":sum(e["outcome"]["gain"] for e in events),"cpu_ns":time.process_time_ns()-start,"initial_weight_sha256":initial_hash,"final_weight_sha256":digest([x["weights"] for x in st]),"weights":[x["weights"] for x in st],"events":events,"final_receipt":last}
def main(out):
    out.mkdir(parents=True,exist_ok=True);assert not set(TRAIN)&set(TEST)
    protocol={"train_seeds":TRAIN,"test_seeds":TEST,"budget":BUDGET,"arms":ARMS,"skills_per_world":N,"query_pool":32,"curiosity_score":"predicted_ig * predicted_conditional_utility * predicted_verification * diagnostic_gap / (0.1 + predicted_cost); gap weights effective utility","utility_proxy":"nonnegative diagnostic accuracy change weighted by public demand, conditional on verification; future heldout improvement separately measured","diagnostic_inputs":16,"heldout_inputs":16,"skill_gate":.875,"predictor_steps":1600,"score":"acquired skills per consumed abstract unit, retention, actual CPU; paired worlds","scope":"synthetic reference and small real neural weights; no actual organ integration; no independent custody"}
    write(out/"protocol.json",protocol)
    weights,n=train_predictor();write(out/"predictor-weights.json",weights)
    rows=[]
    for seed in TEST:
        for arm in ARMS:rows.append(episode(seed,arm,weights))
        rr=rows[-len(ARMS):];assert len({x["initial_weight_sha256"] for x in rr})==1
        print("CURIOSITY_WORLD "+json.dumps({"seed":seed,"arms":{x["arm"]:{k:x[k] for k in ("acquired","lost","weighted_gain","spent")} for x in rr}}),flush=True)
    summary={}
    for arm in ARMS:
        rr=[x for x in rows if x["arm"]==arm];ev=[e for x in rr for e in x["events"]]
        ac=sum(x["acquired"] for x in rr);spent=sum(x["spent"] for x in rr)
        verified=[e for e in ev if e["outcome"]["verified"]]
        summary[arm]={"worlds":len(rr),"acquired":ac,"lost":sum(x["lost"] for x in rr),"spent":spent,"acquired_per_unit":ac/spent,"weighted_gain":sum(x["weighted_gain"] for x in rr),"mean_gain":sum(x["mean_gain"] for x in rr)/len(rr),"cpu_ns":sum(x["cpu_ns"] for x in rr),"queries":len(ev),"verified":len(verified),"verification_brier":sum((e["precommit"]["prediction"]["verified"]-int(e["outcome"]["verified"]))**2 for e in ev)/len(ev),"verification_prior_brier":sum((e["precommit"]["query"]["quality"]-int(e["outcome"]["verified"]))**2 for e in ev)/len(ev),"conditional_ig_reference_mae":sum(abs(e["precommit"]["query"]["ig"]-e["outcome"]["gain"]) for e in verified)/max(1,len(verified)),"conditional_utility_zero_mae":sum(e["outcome"]["utility"] for e in verified)/max(1,len(verified)),"cost_prior_mae":sum(abs(e["precommit"]["query"]["cost"]+.5-e["outcome"]["cost"]) for e in ev)/len(ev),"conditional_ig_mae":sum(abs(e["precommit"]["prediction"]["ig"]-e["outcome"]["gain"]) for e in verified)/max(1,len(verified)),"conditional_utility_mae":sum(abs(e["precommit"]["prediction"]["utility"]-e["outcome"]["utility"]) for e in verified)/max(1,len(verified)),"cost_mae":sum(abs(e["precommit"]["prediction"]["cost"]-e["outcome"]["cost"]) for e in ev)/len(ev)}
    def verify_chain(row):
        previous=None;remaining=BUDGET;seen=set()
        for i,ev in enumerate(row["events"]):
            pre=ev["precommit"];q=pre["query"];key=(q["skill"],q["query"])
            if digest({k:v for k,v in pre.items() if k!="sha256"})!=pre["sha256"] or digest({k:v for k,v in ev.items() if k!="sha256"})!=ev["sha256"]:return False
            if pre["seq"]!=i or pre["previous"]!=previous or key in seen or pre["budget_before"]!=remaining:return False
            remaining-=ev["outcome"]["cost"]
            if remaining!=ev["budget_after"] or remaining<0:return False
            if not ev["outcome"]["verified"] and (ev["outcome"]["label"] is not None or ev["outcome"]["gain"]!=0 or ev["outcome"]["utility"]!=0):return False
            previous=ev["sha256"];seen.add(key)
        return previous==row["final_receipt"] and BUDGET-remaining==row["spent"]
    assert all(verify_chain(x) for x in rows)
    bad=copy.deepcopy(rows[0]);bad["events"][0]["outcome"]["cost"]+=1
    assert not verify_chain(bad)
    c=summary["curiosity"];controls=[summary[x] for x in ARMS if x!="curiosity"]
    checks={"receipt_chain_and_tamper":True,"budget":all(x["spent"]<=BUDGET for x in rows),"real_weight_changes":all(x["initial_weight_sha256"]!=x["final_weight_sha256"] for x in rows if x["verified"]>0),"curiosity_acquisition_efficiency":c["acquired_per_unit"]>max(x["acquired_per_unit"] for x in controls),"curiosity_weighted_gain":c["weighted_gain"]>max(x["weighted_gain"] for x in controls),"no_more_lost_than_best":c["lost"]<=min(x["lost"] for x in controls)}
    report={"status":"SYNTHETIC_CURIOSITY_PASS" if all(checks.values()) else "SHADOW_FAIL","checks":checks,"summary":summary,"predictor_training_examples":n,"predictor_steps":1600,"predictor_sha256":digest(weights),"worlds":len(TEST),"sessions":len(rows),"independent_custody":False,"native_akinator":False,"original_tachyon":False,"external_dispatch":False,"gs_delta":0,"home":"HOLD","paid_calls":0,"pc_used":False,"scope":"actual logistic neuron updates on synthetic task families; public diagnostic labels, finite query pool and exact simulated verification. No claim of discovering arbitrary new knowledge, global organ integration or actual provider cost. Predictor trained on random development rollouts; heldout labels only used for final scoring."}
    write(out/"rows.json",rows);write(out/"report.json",report);print("CURIOSITY_R15A "+json.dumps(report),flush=True)
    assert checks["budget"] and checks["real_weight_changes"]
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
