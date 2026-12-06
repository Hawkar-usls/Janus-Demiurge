"""Disjoint multi-size calibration and test; independent subset oracles, paired timings."""
import itertools,json,os,random,time,statistics,platform
from pathlib import Path
from janus_model.algorithmic.metacognition import METHODS,feature,route
from janus_model.algorithmic.runtime import digest
from tools.key_cat_log_daily import sha,write_once,REPO
def team_case(rng):
    k=rng.randint(2,8);n=rng.randint(3,12);skills=[chr(97+i) for i in range(k)]
    return {"required":skills,"agents":[{"id":str(i),"cost":rng.randint(1,12),"skills":[s for s in skills if rng.random()<.35]} for i in range(n)],"budget":rng.randint(1,30)}
def eye_case(rng):
    k=rng.randint(2,6);n=rng.randint(2,8);causes=[chr(97+i) for i in range(k)]
    tests=[]
    for i in range(n):
        tests.append({"id":str(i),"cost":rng.randint(0,6),"distinguishes":[list(p) for p in itertools.combinations(causes,2) if rng.random()<.4],"failure_domains":[s for s in "wxyz" if rng.random()<.3],"depends_on":[str(j) for j in range(i) if rng.random()<.13],"available":rng.random()>.2})
    return {"cause_classes":causes,"tests":tests,"requirements":{"required_independent_separators_per_pair":rng.choice([1,2]),"unknown_independence_conflicts":True,"max_exact_tests":8,"max_tied_solutions":8},"already_acquired":[]}
def oracle(kind,r):
    if kind=="team":
        a=r["agents"];required=set(r["required"])
        return any(sum(x["cost"] for x in g)<=r["budget"] and required<=set(s for x in g for s in x["skills"]) for n in range(len(a)+1) for g in itertools.combinations(a,n))
    tests=r["tests"];k=r["requirements"]["required_independent_separators_per_pair"]
    for n in range(len(tests)+1):
        for g in itertools.combinations(tests,n):
            ids={x["id"] for x in g}
            if not all(x["available"] and set(x["depends_on"])<=ids for x in g):continue
            good=True
            for p in itertools.combinations(r["cause_classes"],2):
                sep=[x for x in g if list(p) in x["distinguishes"]]
                if not sep or k==2 and not any(a["failure_domains"] and b["failure_domains"] and set(a["failure_domains"]).isdisjoint(b["failure_domains"]) for a,b in itertools.combinations(sep,2)):good=False;break
            if good:return True
    return False
def make(seed,n,seen):
    rng=random.Random(seed);out=[]
    for kind,fn in (("team",team_case),("eye",eye_case)):
        count=0
        while count<n:
            r=fn(rng);h=digest(r)
            if h in seen:continue
            seen.add(h);out.append((kind,r,oracle(kind,r),h));count+=1
    rng.shuffle(out);return out
def measure(fn,r,y,repeat=5):
    samples=[]
    for _ in range(repeat):
        t=time.perf_counter_ns();v=fn(r);samples.append(time.perf_counter_ns()-t)
        if v!=y:raise AssertionError("oracle disagreement")
    return int(statistics.median(samples))
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    seen=set();train=make(2601,180,seen);test=make(2602,240,seen);rng=random.Random(2603)
    def profile(rows):
        result=[]
        for k,r,y,h in rows:
            methods=list(METHODS[k]);rng.shuffle(methods);times={n:measure(METHODS[k][n],r,y) for n in methods}
            result.append({"kind":k,"key":feature(k,r),"request_sha256":h,"expected":y,"times_ns":times})
        return result
    tr=profile(train);groups={}
    for z in tr:groups.setdefault(z["key"],[]).append(z["times_ns"])
    policy={};forecast={}
    for k,items in groups.items():
        med={m:statistics.median([x[m] for x in items]) for m in METHODS[k.split(":")[0]]}
        name=min(med,key=med.get);policy[k]=name;forecast[k]={"method":name,"median_ns":med[name],"n":len(items)}
    # Freeze trained policy before the holdout measurement.
    out=Path("runtime/r26");out.mkdir(parents=True,exist_ok=True)
    (out/"POLICY.json").write_text(json.dumps({"policy":policy,"forecast":forecast},sort_keys=True))
    te=profile(test);summary={}
    for (k,r,y,h),z in zip(test,te):
        t=measure(lambda q:route(k,q,policy)[0],r,y);z["routed_ns"]=t;z["chosen"]=policy.get(z["key"],"exact")
        pred=forecast.get(z["key"]);z["forecast_ns"]=pred["median_ns"] if pred else None
        s=summary.setdefault(k,{"n":0,"exact_ns":0,"prior_ns":0,"fast_ns":0,"routed_ns":0,"oracle_min_ns":0,"choices":{},"forecast_relative_errors":[],"unseen_buckets":0})
        s["n"]+=1
        for m in METHODS[k]:s[m+"_ns"]+=z["times_ns"][m]
        s["routed_ns"]+=t;s["oracle_min_ns"]+=min(z["times_ns"].values());s["choices"][z["chosen"]]=s["choices"].get(z["chosen"],0)+1
        if pred:s["forecast_relative_errors"].append(abs(pred["median_ns"]-z["times_ns"][z["chosen"]])/max(1,z["times_ns"][z["chosen"]]))
        else:s["unseen_buckets"]+=1
    for s in summary.values():
        errors=s.pop("forecast_relative_errors");s["median_absolute_relative_forecast_error"]=statistics.median(errors) if errors else None
    # Runtime preference is only a research conclusion; no mutable production policy.
    d={"schema":"janus.algorithmic.r26.metrology.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"training":len(train),"holdout":len(test),"oracle_agreement":len(train)+len(test),"policy":policy,"forecast":forecast,"summary":summary,"timing":{"clock":"perf_counter_ns","repetitions":5,"statistic":"per-case median","platform":platform.platform(),"includes_router_feature_cost":True,"cold_start":False},"profiles_sha256":sha(tr+te),"home":False,"independent_snap":False,"gs_delta":None,"paid_budget":0,"provider_calls":0}
    d["receipt_sha256"]=sha(d);(out/"PROFILES.json").write_text(json.dumps(tr+te));(out/"RECEIPT.json").write_text(json.dumps(d,indent=2))
    # Persist compact per-case metrology in separate immutable receipts.
    for name,rows in (("train",tr),("test",te)):
        p={"schema":"janus.i0.r26.profiles.v1","run_id":d["run_id"],"split":name,"rows":rows};p["receipt_sha256"]=sha(p);print("PROFILE_COMMIT",write_once("metabolism","algorithmic-r26-"+name+"-"+d["run_id"],p,os.environ["KEY_HISTORY_WRITE_TOKEN"]))
    print("RESULT",json.dumps({k:v for k,v in d.items() if k not in ("policy","forecast")}));print("RECEIPT_COMMIT",write_once("metabolism","algorithmic-r26-"+d["run_id"],d,os.environ["KEY_HISTORY_WRITE_TOKEN"]))
if __name__=="__main__":main()
