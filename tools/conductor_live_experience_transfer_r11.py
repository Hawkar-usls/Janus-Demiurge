"""Additional prospective cross-organ generalization exam. No training or promotion.

Collection and scoring are separate: only authenticated source receipts are
accumulated before the first sufficient cohort; no predictions on HOLD.
"""
import json
import os
import re
from collections import Counter
from pathlib import Path
from datetime import datetime
from urllib.parse import quote

PROTOCOL=Path("protocol/ARCUS_CROSS_ORGAN_TRANSFER_R1_1.json")
LABELS=("success","failure")
MAX_PER_ORGAN=4
MAX_READS=75
MAX_ROOTS=96
MIN_ROWS=6
MIN_RUNS=6
MIN_ORGANS=3
MIN_CLASS_ORGANS=2

def utc(s):
    v=datetime.fromisoformat(s.replace("Z","+00:00"))
    if v.tzinfo is None:raise ValueError("NAIVE_TIME")
    return v

def workflow_path(value):
    # The API may report a reusable workflow or a ref-qualified path.
    # Do not normalize away provenance: only native paths accepted by intake.
    return isinstance(value,str) and re.fullmatch(r"\.github/workflows/[A-Za-z0-9_.-]{1,120}\.ya?ml",value) is not None

def eligible(m,repo,cutoff):
    return (m.get("head_branch")=="main" and m.get("status")=="completed"
            and m.get("conclusion") in LABELS and (m.get("repository") or {}).get("full_name")==repo
            and (m.get("head_repository") or {}).get("full_name")==repo
            and type(m.get("id")) is int and m["id"]>0
            and type(m.get("run_attempt")) is int and m["run_attempt"]>0
            and workflow_path(m.get("path")) and isinstance(m.get("created_at"),str)
            and utc(m["created_at"])>cutoff)

def source_order(items,repo,cutoff,known):
    # Deterministic, label-blind selection of newest not-yet-collected runs.
    return sorted((m for m in items if eligible(m,repo,cutoff)
                   and (repo,m["id"],m["run_attempt"]) not in known),
                  key=lambda m:(utc(m["created_at"]),m["id"]),reverse=True)[:MAX_PER_ORGAN]

def unique_cohort(records):
    rows=[];seen=set()
    for rec in sorted(records,key=lambda q:(q["created_at"],q["root"])):
        for r in rec["rows"]:
            k=(r["feature_key"],r["target"])
            if k not in seen:
                seen.add(k);rows.append(r)
    return rows

def admission(rows):
    counts=Counter(r["target"] for r in rows)
    roots={r["root"] for r in rows};organs={r["repository"] for r in rows}
    class_organs={c:len({r["repository"] for r in rows if r["target"]==c}) for c in LABELS}
    ok=(all(counts[c]>=MIN_ROWS for c in LABELS) and len(roots)>=MIN_RUNS
        and len(organs)>=MIN_ORGANS and min(class_organs.values())>=MIN_CLASS_ORGANS)
    return {"ready":ok,"unique_counts":dict(counts),"source_runs":len(roots),
            "organs":len(organs),"class_organs":class_organs}

def main():
    import torch
    import resource
    from janus_model import train_registry as n
    from tools import conductor_live_experience_train_r1 as t
    from tools import conductor_live_experience_exam_r1 as e
    from tools.conductor_organism_observation import gh_read
    from tools.beacon_external_receiver import sha,check
    from tools.demiurge_agent_r53 import tensors
    from tools.arcus_elastic_context import recommend_budget
    t.need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
           and os.environ.get("GITHUB_REF")=="refs/heads/main"
           and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","TRANSFER_SCOPE")
    root=t.ROOT/"CROSS_ORGAN_R11"
    if (root/"exam.json").exists():return
    if not (t.ROOT/"result.json").is_file():return
    result=t.read(t.ROOT/"result.json");plan=t.read(t.ROOT/"plan.json")
    spec=json.loads(t.git("show","HEAD:"+str(PROTOCOL)))
    t.need(spec["schema"]=="janus.arcus.cross_organ_transfer.r1.1" and spec["authority"] is False
           and spec["candidate_plan"]==plan["sha256"]==result["plan"]
           and spec["candidate_result"]==result["sha256"] and result["production_promotion"] is False
           and result["independent_exam"] is False and result["producer_run"]!=os.environ["GITHUB_RUN_ID"],
           "TRANSFER_FROZEN_BIND")
    protocols=t.git("log","--diff-filter=A","--format=%H","HEAD","--",PROTOCOL).decode().splitlines()
    t.need(len(protocols)==1,"TRANSFER_PROTOCOL_PUBLICATION")
    precommit=protocols[0]
    for p in (PROTOCOL,Path(__file__).resolve().relative_to(Path.cwd().resolve())):
        t.need(t.git("rev-parse",f"{precommit}:{p}")==t.git("rev-parse",f"HEAD:{p}"),"TRANSFER_PROTOCOL_CHANGED")
    pub=spec["candidate_publication"]
    reads=0
    def api(endpoint):
        nonlocal reads
        t.need(reads<MAX_READS,"TRANSFER_READ_BUDGET")
        reads+=1
        return gh_read(endpoint)
    timestamps=[]
    for commit in (pub,precommit):
        m=api(f"repos/Hawkar-usls/Janus-Demiurge/commits/{commit}")
        t.need(isinstance(m,dict) and m.get("sha")==commit,"TRANSFER_PUBLICATION_API")
        timestamps.append(utc(m["commit"]["committer"]["date"]))
    cutoff=max(timestamps)
    for p in (t.ROOT/"plan.json",t.ROOT/"result.json",t.ROOT/"OWN.pt",t.ROOT/"EXPERIENCE.pt",t.ROOT/"frozen-parent.pt"):
        t.need(t.git("rev-parse",f"{pub}:{p}")==t.git("rev-parse",f"HEAD:{p}"),"TRANSFER_FROZEN_BLOB")
    train_repos={g["identity"]["repository"].lower() for g in plan["groups"]}
    train_versions={g["workflow_blob"] for g in plan["groups"]}
    train_features=set(plan["train_feature_frequencies"])
    repos=spec["repositories"]
    t.need(isinstance(repos,list) and len(repos)==len(set(repos))==8
           and all(t.intake.REPO.fullmatch(r) and r.lower() not in train_repos
                   and r.lower()!="hawkar-usls/janus-demiurge" for r in repos),"TRANSFER_REPOSITORY_SCOPE")
    ctx=plan["elastic_context"]["candidate_context"]
    parent_ctx=plan["elastic_context"]["parent_context"]
    budget_cap=plan["elastic_context"]["demand_decision"]["execution_cap"]
    t.need(128<=parent_ctx<=ctx<=budget_cap<=t.ELASTIC_CHECKPOINT_LIMIT,"TRANSFER_CONTEXT")
    dest=root/"sources";dest.mkdir(parents=True,exist_ok=True)
    records=[];known=set()
    paths=sorted(dest.glob("*.json"))
    t.need(len(paths)<=MAX_ROOTS,"TRANSFER_SOURCE_BOUND")
    for p in paths:
        q=t.read(p);i=q["identity"]
        t.need(q["precommit"]==precommit and q["plan"]==plan["sha256"] and q["result"]==result["sha256"]
               and p.stem==q["root"]==sha(i) and i["repository"] in repos and utc(q["created_at"])>cutoff
               and q["workflow_blob"] not in train_versions and q["authority"] is False
               and 0<len(q["rows"])<=256
               and all(r["repository"]==i["repository"] and r["root"]==q["root"]
                       and r["feature_key"]==sha(r["feature"]) and r["feature_key"] not in train_features
                       and r["target"] in LABELS and 0<len(r["feature"])<=ctx for r in q["rows"]),
               "TRANSFER_SOURCE_RECEIPT")
        records.append(q);known.add((i["repository"],i["run"],i["attempt"]))
    diagnostics=[]
    # Every organ gets an independent fixed scan budget, no dispatches.
    for repo in repos:
        if reads>=MAX_READS:break
        d={"repository":repo,"status":"OK","listed":0,"eligible_new":0,"accepted":0,
           "known_version":0,"version_unavailable":0,"jobs_unavailable":0,"no_novel_features":0}
        diagnostics.append(d)
        if len(records)>=MAX_ROOTS:d["status"]="SOURCE_CAP_REACHED";continue
        date=quote(">"+cutoff.isoformat().replace("+00:00","Z"),safe="")
        obj=api(f"repos/{repo}/actions/runs?branch=main&status=completed&created={date}&per_page=50")
        if not isinstance(obj,dict) or not isinstance(obj.get("workflow_runs"),list) or len(obj["workflow_runs"])>50:
            d["status"]="LIST_UNAVAILABLE";continue
        d["listed"]=len(obj["workflow_runs"])
        d["unsupported_workflow_paths"]=sum(not workflow_path(m.get("path")) for m in obj["workflow_runs"])
        d["list_complete"]=obj.get("total_count")==d["listed"]
        candidates=source_order(obj["workflow_runs"],repo,cutoff,known)
        d["eligible_new"]=len(candidates)
        for m in candidates:
            if reads+2>MAX_READS or len(records)>=MAX_ROOTS:break
            try:
                i=t.intake.identity({"repository":repo,"workflow":m["path"],"run_id":m["id"],
                                     "run_attempt":m["run_attempt"],"head":m["head_sha"]})
            except (ValueError,KeyError,TypeError):
                d["identity_rejected"]=d.get("identity_rejected",0)+1
                continue
            rroot=sha(i)
            if (dest/(rroot+".json")).exists():continue
            v=api(f"repos/{repo}/contents/{i['workflow']}?ref={i['head']}")
            if not isinstance(v,dict) or v.get("type")!="file" or v.get("path")!=i["workflow"] or not isinstance(v.get("sha"),str) or not t.HEX.fullmatch(v["sha"]):
                d["version_unavailable"]+=1;continue
            if v["sha"] in train_versions:d["known_version"]+=1;continue
            jobs=api(f"repos/{repo}/actions/runs/{i['run']}/attempts/{i['attempt']}/jobs?per_page=50")
            if not isinstance(jobs,dict) or not isinstance(jobs.get("jobs"),list) or jobs.get("total_count")!=len(jobs["jobs"]) or not 0<len(jobs["jobs"])<=50:
                d["jobs_unavailable"]+=1;continue
            local=[];seen=set();oversize=set()
            for job in jobs["jobs"]:
                if job.get("run_id")!=i["run"] or job.get("status")!="completed" or not isinstance(job.get("name"),str):continue
                for step in job.get("steps") or []:
                    target=step.get("conclusion")
                    if target not in LABELS or step.get("status")!="completed" or not isinstance(step.get("name"),str):continue
                    ids=t.feature(i["workflow"],job["name"],step["name"])
                    if ids is None:continue
                    key=sha(ids)
                    if key in train_features:continue
                    if len(ids)>budget_cap:oversize.add(key)
                    if len(ids)>ctx or (key,target) in seen:continue
                    seen.add((key,target))
                    local.append({"root":rroot,"repository":repo,"feature":ids,"feature_key":key,
                                  "target":target,"job":job["name"],"step":step["name"]})
            if not 0<len(local)<=256:
                d["no_novel_features"]+=1;continue
            rec={"schema":"janus.arcus.cross_organ.source.v1","root":rroot,"identity":i,
                 "created_at":m["created_at"],"workflow_blob":v["sha"],"precommit":precommit,
                 "plan":plan["sha256"],"result":result["sha256"],"run_metadata_sha256":sha(m),
                 "jobs_observation_sha256":sha(jobs),"rows":local,"over_budget_keys":sorted(oversize),
                 "authority":False}
            p=dest/(rroot+".json");t.write(p,rec);records.append(t.read(p))
            known.add((repo,i["run"],i["attempt"]));d["accepted"]+=1
    rows=unique_cohort(records);gate=admission(rows)
    common={"precommit":precommit,"candidate_publication":pub,"cutoff_utc":cutoff.isoformat(),
            "plan":plan["sha256"],"result":result["sha256"],"run":os.environ["GITHUB_RUN_ID"],
            "source_receipts":[{"root":q["root"],"sha256":q["sha256"]} for q in sorted(records,key=lambda q:q["root"])],
            "admission":gate,"coverage":diagnostics,"network_reads":reads,
            "independent_exam":False,"production_promotion":False,"authority":False,
            "gradient_updates_new":0,"complete_cycles_credited":0,"gs_delta":0}
    if not gate["ready"]:
        t.write(root/("hold-"+os.environ["GITHUB_RUN_ID"]+".json"),
                {**common,"schema":"janus.arcus.cross_organ.hold.v1","status":"HOLD_FUTURE_CROSS_ORGAN_COHORT"})
        print("LIVE_CROSS_ORGAN_HOLD",json.dumps(gate,sort_keys=True),flush=True);return
    # Scoring begins only after the frozen, label-independent collection rule
    # and the minimum cohort gate have been satisfied. No optimizer is loaded.
    torch.set_num_threads(2)
    models={}
    for arm in ("OWN","EXPERIENCE"):
        m,_=n.load_checkpoint(t.ROOT/(arm+".pt"),expected_sha256=result["arms"][arm]["checkpoint"])
        t.need(tensors(m)==result["arms"][arm]["tensor"] and m.config.context_length==ctx,"TRANSFER_TENSOR")
        models[arm]=m.eval()
    models["FROZEN"],_=n.load_checkpoint(t.ROOT/"frozen-parent.pt",expected_sha256=result["parent"])
    t.need(models["FROZEN"].config.context_length==parent_ctx,"TRANSFER_PARENT_CONTEXT")
    models["FROZEN"].eval()
    majority=max(LABELS,key=lambda c:plan["row_counts"][c]);paired=[]
    for index,r in enumerate(rows):
        ids=r["feature"];r["MAJORITY"]=majority;r["FREQUENCY"]=majority # exact training features excluded
        r["OWN"]=e.predict(models["OWN"],ids)
        r["FROZEN"]=e.predict(models["FROZEN"],ids[-parent_ctx:])
        model=models["EXPERIENCE"]
        if len(ids)>parent_ctx:
            fixed=ids[-parent_ctx:]
            if not paired:e.predict(model,ids);e.predict(model,fixed)
            vals={}
            for key,seq in ((("full",ids),("fixed",fixed)) if index%2==0 else (("fixed",fixed),("full",ids))):
                vals[key]=e.timed_predict(model,seq)
            r["EXPERIENCE"]=vals["full"][0];r["EXPERIENCE_FIXED_WINDOW"]=vals["fixed"][0]
            paired.append({"root":r["root"],"feature_key":r["feature_key"],"tokens":len(ids),
                           "target":r["target"],"full":vals["full"][0],"fixed":vals["fixed"][0],
                           "full_cpu_ns":vals["full"][1],"fixed_cpu_ns":vals["fixed"][1],
                           "full_wall_ns":vals["full"][2],"fixed_wall_ns":vals["fixed"][2]})
        else:
            r["EXPERIENCE"]=e.predict(model,ids);r["EXPERIENCE_FIXED_WINDOW"]=r["EXPERIENCE"]
    keys=("OWN","EXPERIENCE","FROZEN","MAJORITY","FREQUENCY","EXPERIENCE_FIXED_WINDOW")
    metrics={key:e.metric(rows,key) for key in keys}
    score=metrics["EXPERIENCE"];controls=("OWN","FROZEN","MAJORITY","FREQUENCY")
    advantage=all(score["balanced_accuracy"]>metrics[k]["balanced_accuracy"] for k in controls)
    nonregression=all(score["per_class_recall"][c]>=metrics["OWN"]["per_class_recall"][c] for c in LABELS)
    by_organ={}
    for repo in repos:
        subset=[r for r in rows if r["repository"]==repo]
        if {r["target"] for r in subset}==set(LABELS):by_organ[repo]={k:e.metric(subset,k) for k in keys}
    budget=recommend_budget(previous_cap=budget_cap,inherited_context=parent_ctx,rows=paired,
                            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            observed_over_cap=len({k for q in records for k in q["over_budget_keys"]}))
    t.write(root/"exam.json",{**common,"schema":"janus.arcus.cross_organ.exam.v1",
            "status":"CROSS_ORGAN_MEASURED__INDEPENDENT_MAAT_REVIEW_HOLD","rows":rows,
            "metrics":metrics,"per_organ_metrics":by_organ,"paired_context_rows":paired,
            "budget_recommendation":budget,"transfer_advantage":advantage,
            "per_class_nonregression":nonregression,"research_success":advantage and nonregression})
    print("LIVE_CROSS_ORGAN_MEASURED",json.dumps(metrics,sort_keys=True),flush=True)

if __name__=="__main__":main()
