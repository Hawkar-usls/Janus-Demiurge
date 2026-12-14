"""Atlas experience pool: immutable observed step-outcome lessons.
Inspired by AgentEvolver/ExpeL/Voyager/Reflexion; no executable skills or training.
"""
import json,math,os,subprocess
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from tools.beacon_external_receiver import seal,check,sha
ROOT=Path("demiurge/conductor/state/LIVE_EXPERIENCE_INTAKE_R1")
DEST=Path("demiurge/conductor/state/EXTERNAL_EVOLUTION_LESSONS_R1")
PROTOCOL=Path("protocol/ATLAS_EXPERIENCE_LESSONS_R1.json")
LABELS=("success","failure")
def need(x,msg):
    if not x:raise ValueError(msg)
def timepoint(value):
    v=datetime.fromisoformat(value.replace("Z","+00:00"))
    need(v.tzinfo is not None,"NAIVE_TIME")
    return v
def split(roots):
    ordered=sorted(roots,key=lambda r:(timepoint(r["created"]),r["root"]))
    n=2*len(ordered)//3
    while n<len(ordered) and n>0 and timepoint(ordered[n]["created"])==timepoint(ordered[n-1]["created"]):n+=1
    need(0<n<len(ordered),"TEMPORAL_COHORT")
    return ordered[:n],ordered[n:]
def rows(roots):
    out=[]
    for r in roots:
        seen=set()
        for t in r["rows"]:
            k=(t["signature"],t["target"])
            if k in seen:continue
            seen.add(k);out.append({**t,"root":r["root"]})
    return out
def fit(records):
    counts=Counter();memory={}
    for x in records:
        y=x["target"];need(y in LABELS,"TARGET")
        counts[y]+=1
        m=memory.setdefault(x["signature"],{"input":x["input"],"counts":dict.fromkeys(LABELS,0),"sources":[]})
        need(m["input"]==x["input"],"SIGNATURE_COLLISION")
        m["counts"][y]+=1
        m["sources"].append({"root":x["root"],"task_id":x["task_id"],"target":y})
    need(sum(counts.values())>0,"EMPTY_FIT")
    majority=max(LABELS,key=lambda y:counts[y])
    return majority,memory,dict(counts)
def predict(memory,signature,majority):
    m=memory.get(signature)
    if m is None:return majority
    c=m["counts"]
    if c["success"]==c["failure"]:return majority
    return max(LABELS,key=lambda y:c[y])
def evaluate(records,majority,memory):
    total=Counter(x["target"] for x in records)
    result={}
    for arm in ("majority","experience"):
        correct=Counter()
        for x in records:
            y=majority if arm=="majority" else predict(memory,x["signature"],majority)
            if y==x["target"]:correct[y if y in LABELS else x["target"]]+=1
        recall={c:correct[c]/total[c] for c in LABELS if total[c]}
        result[arm]={"accuracy":sum(correct.values())/len(records) if records else None,
                     "recall":recall,"balanced_accuracy":sum(recall.values())/2 if len(recall)==2 else None}
    return {"counts":dict(total),"metrics":result,"known_signature_rows":sum(x["signature"] in memory for x in records)}
def git_json(commit,path):
    raw=subprocess.check_output(["git","show",commit+":"+str(path)],timeout=20)
    need(0<len(raw)<=4000000,"SOURCE_BYTES")
    return json.loads(raw)
def main():
    import hashlib
    from tools import conductor_live_experience_intake_r1 as intake
    from tools import conductor_live_experience_train_r1 as trainer
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    spec=json.loads(PROTOCOL.read_bytes());commit=spec["source_queue_commit"]
    q=git_json(commit,ROOT/"latest.json");check(q)
    need(q["sha256"]==spec["source_queue_sha256"] and q["candidate_groups"]==spec["source_queue_groups"]==len(q["roots"])
         and q["candidate_tasks"]==spec["source_queue_tasks"] and q["authority"] is False
         and q["training_admitted"] is False and q["independent_exam"] is False and len(q["roots"])<=64,"QUEUE_BIND")
    roots=[];seen=set();raw_tasks=0;excluded=0
    for ref in q["roots"]:
        h=ref["root"];need(h not in seen and len(h)==64,"ROOT_DUPLICATE");seen.add(h)
        c=git_json(commit,ROOT/"candidates"/(h+".json"));intake.validate_candidate(c,h)
        i=c["identity"]
        need(c["sha256"]==ref["receipt_sha256"] and i["repository"]==ref["repository"]
             and i["run"]==ref["run"] and len(c["tasks"])==ref["tasks"],"SOURCE_BIND")
        # Reconstruct the observed targets independently of the task list.
        by_id={}
        for job in c["observed_jobs"]:
            for s in job["steps"]:
                k=sha([h,job["id"],s["number"]])
                need(k not in by_id and s["outcome"] in LABELS,"OBSERVED_STEP")
                by_id[k]=(job["name"],s["name"],s["number"],s["outcome"])
        need(len(by_id)==len(c["tasks"]),"TASK_COVERAGE")
        local=[]
        for t in c["tasks"]:
            raw_tasks+=1
            key=t["task_id"];need(key in by_id,"TASK_BIND")
            job,step,num,target=by_id.pop(key)
            expected={"repository":i["repository"],"workflow":i["workflow"],"run":i["run"],
                      "attempt":i["attempt"],"job":job,"step":step,"step_number":num}
            need(t["input"]==expected and t["observed_target"]==target
                 and t["target_kind"]=="EXACT_RECORDED_STEP_OUTCOME","TASK_OBSERVATION")
            ids=trainer.feature(i["workflow"],job,step)
            if ids is None:excluded+=1;continue
            features=[i["repository"],i["workflow"],job,step]
            local.append({"signature":sha(features),"input":features,"target":target,"task_id":key})
        need(not by_id,"UNMATCHED_STEPS")
        if local:roots.append({"root":h,"created":c["run_metadata"]["created_at"],"rows":local})
    need(raw_tasks==q["candidate_tasks"],"TASK_TOTAL")
    a,b=split(roots);train=rows(a);test=rows(b)
    majority,memory,counts=fit(train)
    run=os.environ["GITHUB_RUN_ID"];DEST.mkdir(parents=True,exist_ok=True)
    lesson=seal({"schema":"janus.atlas.experience.lesson_pool.r1","source_queue":q["sha256"],
        "source_commit":commit,"fit_roots":[r["root"] for r in a],"fit_counts":counts,
        "majority":majority,"entries":memory,"status":"OBSERVED_OUTCOME_MEMORY__NOT_CAUSAL_SKILL",
        "authority":False,"automatic_execution":False})
    def write(name,obj):
        with (DEST/(run+"-"+name+".json")).open("x",encoding="utf8") as f:json.dump(obj,f,sort_keys=True,allow_nan=False)
    write("pool",lesson)
    outcome=evaluate(test,majority,memory)
    contrast=sum(all(m["counts"][c]>0 for c in LABELS) for m in memory.values())
    prior=spec["gradient_prior"];r=git_json(commit,prior["source"])
    # Pin exact historical result via git blob, not its displayed summary alone.
    raw=subprocess.check_output(["git","show",commit+":"+prior["source"]],timeout=20)
    actual=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    need(actual==prior["blob"] and r["sha256"]==prior["sha256"] and r["gradient_updates"]==120
         and r["eligible_across_both_seeds"]==["REPLAY"] and r["authority"] is False,"GRADIENT_PRIOR_BIND")
    projection=[v for v in r["arms"] if v["arm"]=="PROJECTION"]
    need(len(projection)==2 and not any(v["gate"]["promote"] for v in projection),"PROJECTION_NEGATIVE")
    result=seal({"schema":"janus.atlas.experience.shadow_result.r1","source":q["sha256"],"pool":lesson["sha256"],
        "run":run,"fit_roots":len(a),"evaluation_roots":len(b),"raw_tasks":raw_tasks,"excluded_features":excluded,
        "fit_rows":len(train),"evaluation_rows":len(test),"memory_signatures":len(memory),"contrastive_signatures":contrast,
        "negative_feedback_rows":counts.get("failure",0),"evaluation":outcome,
        "gradient_prior":{"sha256":r["sha256"],"historical_updates":120,"projection_pass":0,"projection_trials":2,
                         "eligible":["REPLAY"],"status":"PRESERVE_NEGATIVE__NO_BLIND_PROJECTION_ACTIVATION"},
        "status":"RETROSPECTIVE_OBSERVATION_MEMORY__PROSPECTIVE_HOLD","independent_exam":False,
        "production_promotion":False,"authority":False,"gradient_updates_new":0,"gs_delta":0})
    write("result",result)
    print("ATLAS_EXPERIENCE_LESSONS",json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":main()
