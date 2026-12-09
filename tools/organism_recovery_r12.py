"""Acquired systemic immunity: real CI history, time-separated frozen prediction.
Read-only, no operational authority, no causal/native intelligence claim.
"""
import json, os, math, random, hashlib, datetime as dt, collections, sys
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote
from urllib.error import URLError
sys.path.insert(0,str(Path("anarchy/tools").resolve()))
from anarchy_r14_acquired import self_test as immune_test
from anarchy_r1_shadow import Observation, Snapshot, evaluate
OUT=Path("recovery-r12"); OUT.mkdir(exist_ok=True)
REPOS=("Janus_Genesis","Janus_Cinema","Janus-Demiurge","janus-lapis","Janus-Cosmos","Demi_Head","janus-distributed-ai-swarm","Janus-Fundamentum")
NEG={"failure","timed_out","startup_failure","action_required"}
def canon(x): return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(x): return hashlib.sha256(canon(x)).hexdigest()
def write(name,x): (OUT/name).write_bytes(canon(x)+b"\n")
def now(): return dt.datetime.now(dt.timezone.utc).isoformat()
def stamp(x): return dt.datetime.fromisoformat(x.replace("Z","+00:00"))
def get(path):
    req=Request("https://api.github.com/"+path,headers={"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json","User-Agent":"JANUS-R12"})
    with urlopen(req,timeout=30) as f:
        raw=f.read(12_000_001)
        if len(raw)>12_000_000: raise ValueError("response bound")
        return json.loads(raw)
def collect():
    quota=get("rate_limit")["resources"]["core"]["remaining"]
    if quota<16: raise RuntimeError("HOLD_READ_QUOTA")
    rows=[]; excluded=collections.Counter(); unavailable=[]
    observed=set()
    for repo in REPOS:
        try: runs=get("repos/Hawkar-usls/"+repo+"/actions/runs?per_page=100")["workflow_runs"]
        except (OSError,ValueError,KeyError) as e:
            unavailable.append({"repo":repo,"reason":type(e).__name__});continue
        for r in runs:
            try:
                ident=(repo,r["id"])
                if ident in observed: excluded["duplicate"]+=1;continue
                observed.add(ident)
                if r["repository"]["full_name"].lower()!=("Hawkar-usls/"+repo).lower(): raise ValueError("repository")
                if r["status"]!="completed": excluded["incomplete"]+=1;continue
                c=r["conclusion"]
                if c not in NEG|{"success"}: excluded["ambiguous_conclusion"]+=1;continue
                created=stamp(r["created_at"]); finished=stamp(r["updated_at"])
                if finished<created or finished>stamp(now()): raise ValueError("time")
                path=r["path"].split("@")[0]
                if not path.startswith(".github/workflows/"): excluded["path"]+=1;continue
                rows.append({"repo":repo,"id":r["id"],"path":path,"event":r["event"],"created":created.isoformat(),"finished":finished.isoformat(),"y":int(c in NEG),"sha":r["head_sha"]})
            except (ValueError,KeyError,TypeError,AttributeError): excluded["invalid"]+=1
    rows.sort(key=lambda r:(r["created"],r["repo"],r["id"]))
    return rows,dict(excluded),unavailable,quota
def wf(r): return r["repo"]+":"+r["path"]
def features(r):
    t=stamp(r["created"])
    return ["bias","repo:"+r["repo"],"wf:"+wf(r),"event:"+r["event"],"hour:"+str(t.hour//6),"weekday:"+str(t.weekday())]
def prob(w,r):
    z=max(-30,min(30,sum(w.get(k,0.) for k in features(r))))
    return 1/(1+math.exp(-z))
def train_model(train):
    w={}; rng=random.Random(1202); order=list(train)
    for epoch in range(24):
        rng.shuffle(order)
        for r in order:
            p=prob(w,r)
            for k in features(r): w[k]=w.get(k,0.)+.04*(r["y"]-p-.002*w.get(k,0.))
    return w
def metric(rows,ps):
    n=len(rows)
    if not n:return {"n":0,"brier":None,"accuracy":None}
    return {"n":n,"brier":sum((p-r["y"])**2 for r,p in zip(rows,ps))/n,"accuracy":sum((p>=.5)==bool(r["y"]) for r,p in zip(rows,ps))/n,"false_alerts":sum(p>=.5 and r["y"]==0 for r,p in zip(rows,ps)),"misses":sum(p<.5 and r["y"]==1 for r,p in zip(rows,ps))}
def main():
    immune_test()
    prior=Path("parent-evidence/synthetic-weights.json")
    parent_hash=hashlib.sha256(prior.read_bytes()).hexdigest()
    parent=json.loads(prior.read_text()); assert parent["admitted"] is False
    rows,excluded,unavailable,quota=collect()
    write("historical-observations.json",{"rows":rows,"excluded":excluded,"unavailable":unavailable,"collected_at":now()})
    if len(rows)<120: raise RuntimeError("HOLD_SAMPLE_SIZE")
    cutoff=rows[int(.7*len(rows))]["created"]
    train=[r for r in rows if r["created"]<cutoff and r["finished"]<cutoff]
    test=[r for r in rows if r["created"]>=cutoff]
    assert not ({(r["repo"],r["id"]) for r in train}&{(r["repo"],r["id"]) for r in test})
    assert all(r["finished"]<cutoff for r in train)
    # Freeze the parameters before calculating any held-out metrics.
    w=train_model(train); global_p=(sum(r["y"] for r in train)+1)/(len(train)+2)
    stats=collections.defaultdict(lambda:[0,0])
    for r in train: stats[wf(r)][0]+=r["y"];stats[wf(r)][1]+=1
    frozen={"weights":w,"cutoff":cutoff,"global_p":global_p,"workflow_counts":dict(stats),"training_digest":digest(train),"parent_weights_sha256":parent_hash,"admitted":False}
    write("frozen-model.json",frozen)
    def baseline(r):
        a,b=stats.get(wf(r),(0,0))
        return (a+2*global_p)/(b+2)
    p=[prob(w,r) for r in test]; b=[baseline(r) for r in test]
    metrics={"global":metric(test,[global_p]*len(test)),"workflow":metric(test,b),"candidate":metric(test,p)}
    novel=[r for r in test if wf(r) not in stats]
    failures=sum(r["y"] for r in test); successes=len(test)-failures
    gain={k:(metrics[k]["brier"]-metrics["candidate"]["brier"])/metrics[k]["brier"] if metrics[k]["brier"] else 0. for k in ("global","workflow")}
    gates={"train_size":len(train)>=80,"holdout_size":len(test)>=40,"class_support":min(failures,successes)>=5,"gain_both":min(gain.values())>=.05,"all_repos_observed":not unavailable,"parent_unchanged":hashlib.sha256(prior.read_bytes()).hexdigest()==parent_hash}
    # Original ANARCHY protects unknown; model probabilities never authorize repairs.
    _,guard=evaluate(Snapshot(),0,[Observation("UNOBSERVED","UNKNOWN","unknown-r12",False)],free_budget=0)
    gates["unknown_protection"]=guard["system_debt"]==0 and not guard["repair_candidates"] and "UNOBSERVED" in guard["unknown"]
    # Forecast is for newly created runs after this publication candidate; no retrospective scoring.
    latest={}
    for r in rows:latest[wf(r)]=r
    publication=now()
    forecast=[{"repo":r["repo"],"path":r["path"],"assumed_event":r["event"],"p":prob(w,{**r,"created":publication}),"baseline":baseline(r),"target":"FIRST_NEW_RUN_WITH_MATCHING_EVENT_AND_CREATION_UTC_6H_BIN_AFTER_PUBLICATION","creation_bin":stamp(publication).hour//6,"weekday":stamp(publication).weekday()} for r in latest.values()]
    write("forecast.json",{"created_at":publication,"model_digest":digest(frozen),"pending":forecast,"score":None,"publication_authority":"ARTIFACT_TIMESTAMP_REQUIRED"})
    write("holdout-predictions.json",[{"id":r["id"],"repo":r["repo"],"path":r["path"],"created":r["created"],"outcome":r["y"],"p":v,"workflow_baseline":q} for r,v,q in zip(test,p,b)])
    report={"status":"HISTORICAL_CANDIDATE_PASS" if all(gates.values()) else "HISTORICAL_CANDIDATE_HOLD","production_admission":"HOLD","train":len(train),"test":len(test),"holdout_failures":failures,"holdout_successes":successes,"cutoff":cutoff,"excluded":excluded,"unavailable":unavailable,"metrics":metrics,"relative_brier_gain":gain,"novel_workflow":metric(novel,[prob(w,r) for r in novel]),"gates":gates,"weights_count":len(w),"model_digest":digest(frozen),"parent_weights_sha256":parent_hash,"forecast_pending":len(forecast),"forecast_scored":0,"github_remaining_before":quota,"github_remaining_after":get("rate_limit")["resources"]["core"]["remaining"],"paid_provider_calls":0,"original_autodidact_native_transfer":False,"independent_snap":"NOT_RUN","causal_prevention":False,"gs_delta":0}
    write("report.json",report);print("ORGANISM_RECOVERY_R12="+json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
