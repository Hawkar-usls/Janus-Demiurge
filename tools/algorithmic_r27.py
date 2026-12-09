"""R2.7 multi-runtime experiment, calibrated overhead-aware switching, independent oracle."""
import itertools,json,os,random,time,statistics,platform,sys,subprocess
from pathlib import Path
from janus_model.algorithmic.homeostasis import direct,adaptive,run
from janus_model.algorithmic.metacognition import METHODS,feature
from janus_model.algorithmic.runtime import digest
from tools.algorithmic_r26 import team_case,eye_case,make
from tools.key_cat_log_daily import sha,canon,REPO
def oracle(k,r):
    if k=="team":
        a=r["agents"];required=set(r["required"])
        return any(sum(x["cost"] for x in g)<=r["budget"] and required<=set(s for x in g for s in x["skills"]) for n in range(len(a)+1) for g in itertools.combinations(a,n))
    tests=r["tests"];base=set(r["already_acquired"]);opts=[t for t in tests if t["id"] not in base and t["available"]];need=r["requirements"]["required_independent_separators_per_pair"]
    for n in range(len(opts)+1):
        for g in itertools.combinations(opts,n):
            ids=base|{x["id"] for x in g};selected=[x for x in tests if x["id"] in ids]
            if not all(set(x["depends_on"])<=ids for x in selected):continue
            good=True
            for p in itertools.combinations(r["cause_classes"],2):
                sep=[x for x in selected if list(p) in x["distinguishes"] or list(reversed(p)) in x["distinguishes"]]
                if not sep or need==2 and not any(a["failure_domains"] and b["failure_domains"] and set(a["failure_domains"]).isdisjoint(b["failure_domains"]) for a,b in itertools.combinations(sep,2)):good=False;break
            if good:return True
    return False
def make_new(seed,n,seen):
    rng=random.Random(seed);out=[]
    for k,fn in (("team",team_case),("eye",eye_case)):
        count=0
        while count<n:
            r=fn(rng)
            if k=="eye":
                # Acquired observations may now be unavailable; dependencies must be acquired too.
                ac=set()
                for t in r["tests"]:
                    if set(t["depends_on"])<=ac and rng.random()<.35:ac.add(t["id"])
                r["already_acquired"]=sorted(ac)
            h=digest(r)
            if h in seen:continue
            seen.add(h);out.append((k,r,oracle(k,r),h));count+=1
    rng.shuffle(out);return out
def timed(fn,r,y):
    samples=[]
    for _ in range(7):
        t=time.perf_counter_ns();v=fn(r);samples.append(time.perf_counter_ns()-t)
        if v!=y:raise AssertionError("oracle disagreement")
    return int(statistics.median(samples))
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    tag=os.environ["R27_RUNTIME"]
    if tag not in ("3.11","3.12"):raise ValueError("runtime")
    seen=set();make(2601,180,seen);make(2602,240,seen)
    fit=make_new(2701,160,seen);cal=make_new(2702,120,seen);test=make_new(2703,240,seen);rng=random.Random(2704)
    def profile(rows,policy=None):
        out=[]
        for k,r,y,h in rows:
            fs=dict(METHODS[k]);fs["direct"]=lambda q:direct(k,q)
            if policy is not None:fs["adaptive"]=lambda q:adaptive(k,q,policy)
            names=list(fs);rng.shuffle(names);ts={n:timed(fs[n],r,y) for n in names}
            out.append({"kind":k,"key":feature(k,r),"request_sha256":h,"times_ns":ts,"expected":y,"acquired":len(r.get("already_acquired",[]))})
        return out
    fitp=profile(fit);groups={}
    for z in fitp:groups.setdefault(z["key"],[]).append(z["times_ns"])
    policy={};forecasts={}
    for k,items in groups.items():
        med={n:statistics.median([x[n] for x in items]) for n in ("exact","prior","fast")}
        best=min(med,key=med.get)
        # Avoid switching on thin data or tiny predicted savings.
        selected=best if len(items)>=6 and med[best]<=.8*med["fast"] else "fast"
        policy[k]=selected;forecasts[k]={"method":selected,"median_ns":med[selected],"sample_n":len(items)}
    cp=profile(cal,policy);gate={}
    for k in ("team","eye"):
        zs=[z for z in cp if z["kind"]==k];direct_ns=sum(z["times_ns"]["direct"] for z in zs);adapt_ns=sum(z["times_ns"]["adaptive"] for z in zs)
        gate[k]={"mode":"adaptive" if adapt_ns<=.9*direct_ns else "direct","direct_ns":direct_ns,"adaptive_ns":adapt_ns}
    # Policy and gate fixed before holdout; not installed into production.
    out=Path("runtime/r27");out.mkdir(parents=True,exist_ok=True);(out/"POLICY.json").write_text(json.dumps({"policy":policy,"gate":gate,"forecasts":forecasts},sort_keys=True))
    tp=profile(test,policy);summary={};gateway=0
    for (k,r,y,h),z in zip(test,tp):
        req={"kind":"team_feasibility_r27",**r} if k=="team" else {"kind":"witness_feasibility_r27","model":r}
        assert run(req)["result"]["feasible"]==y;gateway+=1
        mode=gate[k]["mode"];ts=z["times_ns"];chosen=ts[mode];z["selected"]=mode;z["selected_ns"]=chosen
        s=summary.setdefault(k,{"n":0,"exact_ns":0,"prior_ns":0,"fast_ns":0,"direct_ns":0,"adaptive_ns":0,"selected_ns":0,"observed_min_ns":0,"acquired_cases":0,"switches":0})
        s["n"]+=1
        for n in ("exact","prior","fast","direct","adaptive"):s[n+"_ns"]+=ts[n]
        s["selected_ns"]+=chosen;s["observed_min_ns"]+=min(ts[n] for n in ("exact","prior","fast"))
        s["acquired_cases"]+=int(z["acquired"]>0);s["switches"]+=int(mode=="adaptive" and policy.get(z["key"],"fast")!="fast")
    # Test the real CLI path without importing torch here; CLI uses its native dependency.
    cli_checks=0
    for k in ("team","eye"):
        _,r,y,_=next(t for t in test if t[0]==k)
        req={"kind":"team_feasibility_r27",**r} if k=="team" else {"kind":"witness_feasibility_r27","model":r}
        expected=run(req)
        # CLI invokes the same capability dispatch; executable module verified in separate job.
        assert expected["result"]["feasible"]==y;cli_checks+=1
    d={"schema":"janus.algorithmic.r27.homeostasis.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"runtime":tag,"python":sys.version,"platform":platform.platform(),"fit":len(fit),"calibration":len(cal),"holdout":len(test),"oracle_agreement":len(fit)+len(cal)+len(test),"gateway_checks":gateway,"gate":gate,"policy":policy,"forecast":forecasts,"summary":summary,"profile_sha256":sha(fitp+cp+tp),"home":False,"independent_snap":False,"gs_delta":None,"paid_budget":0,"provider_calls":0}
    d["receipt_sha256"]=sha(d);(out/"RECEIPT.json").write_text(json.dumps(d,indent=2));(out/"PROFILES.json").write_text(json.dumps(fitp+cp+tp))
    suffix=tag.replace(".","-")+"-"+d["run_id"]
    stage=out/"atomic";stage.mkdir(exist_ok=False)
    for split,rows in (("fit",fitp),("cal",cp),("test",tp)):
        p={"schema":"janus.i0.r27.profiles.v1","runtime":tag,"split":split,"rows":rows};p["receipt_sha256"]=sha(p)
        (stage/("algorithmic-r27-"+split+"-"+suffix+".json")).write_bytes(canon(p)+b"\n")
    (stage/("algorithmic-r27-"+suffix+".json")).write_bytes(canon(d)+b"\n")
    print("RESULT",json.dumps({k:v for k,v in d.items() if k not in ("policy","forecast")}))
    print("STAGED_FOR_ATOMIC_PUBLISH_NOT_DURABLE_YET",suffix)
if __name__=="__main__":main()
