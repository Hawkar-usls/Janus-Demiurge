"""Prospective read-only evaluation of frozen live-experience research weights.
Separate run, subsequent events only, no optimizer and no automatic promotion.
"""
import json
import os
import resource
import time
from pathlib import Path
from collections import Counter, defaultdict
from urllib.parse import quote
import torch
from janus_model import train_registry as n
from tools import conductor_live_experience_train_r1 as t
from tools.conductor_organism_observation import gh_read
from tools.beacon_external_receiver import sha,check
from tools.demiurge_agent_r53 import tensors
from tools.arcus_elastic_context import recommend_budget
from tools.conductor_live_experience_source_policy import source_round_robin, POLICY_PATH, POLICY_ID

MAX_WORKFLOWS=6
MAX_RUNS=12
MAX_SOURCE_READS=36
MIN_RUNS=6
MIN_PER_CLASS=6

def metric(rows,key):
    labels=("success","failure")
    recall={c:sum(r[key]==c for r in rows if r["target"]==c)/sum(r["target"]==c for r in rows) for c in labels}
    return {"per_class_recall":recall,"balanced_accuracy":sum(recall.values())/2,
            "accuracy":sum(r[key]==r["target"] for r in rows)/len(rows)}
@torch.no_grad()
def predict(model,ids):
    logits,_=model(torch.tensor([ids],dtype=torch.long))
    pair=logits[0,-1,[t.LABEL["success"],t.LABEL["failure"]]]
    t.need(bool(torch.isfinite(pair).all()),"NONFINITE_PREDICTION")
    return ("success","failure")[int(pair.argmax())]
def timed_predict(model,ids):
    start_cpu=time.process_time_ns();start_wall=time.perf_counter_ns()
    output=predict(model,ids)
    return output,max(1,time.process_time_ns()-start_cpu),max(1,time.perf_counter_ns()-start_wall)

def main():
    t.need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    # Prefer the newest *published* successor by Git ancestry, not lexicographic
    # directory name. Ignore worktree-only candidates from the current run.
    successor_root=t.ROOT.parent/"LIVE_EXPERIENCE_SUCCESSORS_R1"
    eligible=[]
    if successor_root.is_dir():
        for candidate in successor_root.iterdir():
            if not candidate.is_dir() or candidate.is_symlink() or not (candidate/"result.json").is_file() or (candidate/"exam.json").exists():
                continue
            result_file=candidate/"result.json"
            try:
                published=t.git("log","-1","--format=%H","HEAD","--",result_file).decode().strip()
                if not published or t.git("show","HEAD:"+str(result_file))!=result_file.read_bytes():
                    continue
                record=t.read(result_file)
                if record.get("producer_run")==os.environ["GITHUB_RUN_ID"]:
                    continue
                eligible.append((published,candidate))
            except (ValueError,KeyError,OSError):
                continue
    if eligible:
        # git log walks newest reachable commits first; tie-break by path.
        recent=t.git("log","--format=%H","HEAD").decode().splitlines()
        rank={commit:i for i,commit in enumerate(recent)}
        eligible.sort(key=lambda item:(rank.get(item[0],len(rank)),str(item[1])))
        t.ROOT=eligible[0][1]
        print("LIVE_EXAM SUCCESSOR_SELECTED",str(t.ROOT),"publication",eligible[0][0],flush=True)
    result_path=t.ROOT/"result.json"
    if not result_path.is_file() or (t.ROOT/"exam.json").exists():return
    # Only a checkout that actually contains a durable earlier result may examine.
    try:
        result=json.loads(t.git("show","HEAD:"+str(result_path)))
    except Exception:
        print("LIVE_EXAM HOLD_NOT_PUBLISHED");return
    check(result);plan=t.read(t.ROOT/"plan.json")
    t.need(result["plan"]==plan["sha256"] and result["producer_run"]!=os.environ["GITHUB_RUN_ID"]
           and result["production_promotion"] is False and result["independent_exam"] is False,"EXAM_LINEAGE")
    commits=t.git("log","--diff-filter=A","--format=%H","HEAD","--",result_path).decode().splitlines()
    t.need(len(commits)==1,"PUBLICATION_COMMIT")
    publication=commits[0]
    # Prefer server-observed commit time from exact public commit metadata.
    meta=gh_read(f"repos/Hawkar-usls/Janus-Demiurge/commits/{publication}")
    t.need(isinstance(meta,dict) and meta.get("sha")==publication,"PUBLICATION_API")
    candidate_cutoff=t.utc(meta["commit"]["committer"]["date"])
    # A revised collection policy may not retrospectively select outcomes already
    # observed under the former policy. Bind this version before new events exist.
    revisions=t.git("log","--diff-filter=A","--format=%H","HEAD","--",POLICY_PATH).decode().splitlines()
    t.need(len(revisions)==1,"EXAM_COLLECTION_PRECOMMIT")
    precommit=revisions[0]
    for path in (POLICY_PATH,"tools/conductor_live_experience_exam_r1.py",
                 "tools/conductor_live_experience_source_policy.py"):
        t.need(t.git("rev-parse",f"{precommit}:{path}")==t.git("rev-parse",f"HEAD:{path}")
               and t.git("show",f"HEAD:{path}")==Path(path).read_bytes(),
               "EXAM_COLLECTION_POLICY_CHANGED")
    binding=json.loads(t.git("show",f"{precommit}:{POLICY_PATH}"))
    t.need(binding["id"]==POLICY_ID and binding["max_workflows"]==MAX_WORKFLOWS
           and binding["max_runs"]==MAX_RUNS and binding["max_source_reads"]==MAX_SOURCE_READS
           and binding["min_runs"]==MIN_RUNS and binding["min_per_class"]==MIN_PER_CLASS,
           "EXAM_COLLECTION_POLICY_BUDGET")
    policy_meta=gh_read(f"repos/Hawkar-usls/Janus-Demiurge/commits/{precommit}")
    t.need(isinstance(policy_meta,dict) and policy_meta.get("sha")==precommit,"EXAM_COLLECTION_PRECOMMIT_API")
    cutoff=max(candidate_cutoff,t.utc(policy_meta["commit"]["committer"]["date"]))
    # Guard both the frozen plan and weights against post-publication changes.
    arm_names=tuple(sorted(result["arms"]))
    t.need({"OWN","EXPERIENCE"}.issubset(arm_names) and set(arm_names).issubset({"OWN","EXPERIENCE","REPLAY_BALANCED"}),"EXAM_ARM_POLICY")
    for path in (t.ROOT/"plan.json",result_path,*(t.ROOT/(a+".pt") for a in arm_names),t.ROOT/"frozen-parent.pt"):
        t.need(t.git("rev-parse",f"{publication}:{path}")==t.git("rev-parse",f"HEAD:{path}"),"FROZEN_BLOB_CHANGED")
    models={}
    torch.set_num_threads(2)
    for arm in arm_names:
        path=t.ROOT/(arm+".pt")
        m,_=n.load_checkpoint(path,expected_sha256=result["arms"][arm]["checkpoint"])
        t.need(tensors(m)==result["arms"][arm]["tensor"],"EXAM_TENSOR")
        models[arm]=m.eval()
    # Original parent may have advanced: do not silently replace frozen control.
    if t.filehash(t.PARENT)==result["parent"]:
        frozen=t.PARENT
    else:
        frozen=t.ROOT/"frozen-parent.pt"
        if not frozen.is_file():
            print("LIVE_EXAM HOLD_ORIGINAL_PARENT_UNAVAILABLE");return
    models["FROZEN"],_=n.load_checkpoint(frozen,expected_sha256=result["parent"])
    models["FROZEN"].eval()
    elastic=plan.get("elastic_context")
    ctx=models["FROZEN"].config.context_length
    if elastic is not None:
        ctx=elastic["candidate_context"]
        t.need(type(ctx) is int and 128<=ctx<=t.ELASTIC_CHECKPOINT_LIMIT and all(models[a].config.context_length==ctx for a in arm_names),
               "ELASTIC_EXAM_CONTEXT_BIND")
        if "demand_decision" in elastic:
            decision=elastic["demand_decision"]
            t.need(decision["chosen"]==ctx and ctx<=decision["execution_cap"] and ctx**2<=decision["attention_pairs_budget"],
                   "ELASTIC_EXAM_DEMAND_BIND")
        t.need(elastic["parent_context"]==models["FROZEN"].config.context_length,"ELASTIC_EXAM_PARENT_BIND")
    train_versions={g["workflow_blob"] for g in plan["groups"]}
    train_roots={g["root"] for g in plan["groups"]}
    workflows=sorted({(g["identity"]["repository"],g["identity"]["workflow"]) for g in plan["groups"]})
    t.need(len(workflows)<=MAX_WORKFLOWS,"WORKFLOW_BUDGET")
    runs=[];seen=set();rows=[];excluded=[];reads=2
    observed_over_cap=set()
    coverage=[];source_lists=[]
    budget_cap=(elastic.get('demand_decision',{}).get('execution_cap',ctx) if elastic else ctx)
    # Collect all completed outcomes from fixed workflows, not failure-selected lists.
    # Only score newly observed workflow definitions, disjoint from training.
    # List every fixed source before allocating the bounded run-read budget.
    for repo,workflow in workflows:
        if reads>=MAX_SOURCE_READS:break
        diagnostic={"repository":repo,"workflow":workflow,"list_source":None,
                    "list_complete":False,"listed":0,"post_cutoff":0,
                    "known_version":0,"version_unavailable":0,"job_list_unavailable":0,
                    "no_eligible_features":0,"accepted":0,"duplicates":0}
        coverage.append(diagnostic)
        # Query the exact frozen workflow, not the repository's noisy latest
        # 50 runs. Preserve candidate cutoff, also requiring new events after
        # the collection-policy precommit; version exclusion and labels unchanged.
        reads+=1
        filename=quote(workflow.rsplit("/",1)[-1],safe="")
        created=quote(">"+cutoff.isoformat().replace("+00:00","Z"),safe="")
        obj=gh_read(f"repos/{repo}/actions/workflows/{filename}/runs?branch=main&status=completed&created={created}&per_page=50")
        if isinstance(obj,dict) and isinstance(obj.get("workflow_runs"),list):
            diagnostic["list_source"]="EXACT_WORKFLOW_POST_CUTOFF"
            diagnostic["list_complete"]=type(obj.get("total_count")) is int and obj["total_count"]==len(obj["workflow_runs"])
        elif reads<MAX_SOURCE_READS:
            reads+=1
            obj=gh_read(f"repos/{repo}/actions/runs?branch=main&status=completed&per_page=50")
            diagnostic["list_source"]="BOUNDED_REPOSITORY_FALLBACK"
            if isinstance(obj,dict) and isinstance(obj.get("workflow_runs"),list):
                values=obj["workflow_runs"]
                diagnostic["list_complete"]=(type(obj.get("total_count")) is int and obj["total_count"]==len(values)) or bool(values and all(isinstance(v.get("created_at"),str) for v in values) and min(t.utc(v["created_at"]) for v in values)<=cutoff)
        if not isinstance(obj,dict) or not isinstance(obj.get("workflow_runs"),list):
            excluded.append({"repository":repo,"workflow":workflow,"reason":"RUN_LIST_UNAVAILABLE"});continue
        diagnostic["listed"]=len(obj["workflow_runs"])
        eligible_runs=[]
        for m in sorted(obj["workflow_runs"],key=lambda x:(x["created_at"],x["id"])):
            if (m.get("path")!=workflow or m.get("status")!="completed"
                or m.get("conclusion") not in t.LABEL or m.get("head_branch")!="main"
                or (m.get("repository") or {}).get("full_name")!=repo
                or (m.get("head_repository") or {}).get("full_name")!=repo
                or t.utc(m["created_at"])<=cutoff):continue
            eligible_runs.append((repo,workflow,diagnostic,m))
        source_lists.append(eligible_runs)
    for repo,workflow,diagnostic,m in source_round_robin(source_lists):
        if len(runs)>=MAX_RUNS or reads+2>MAX_SOURCE_READS:break
        ident=t.intake.identity({"repository":repo,"workflow":workflow,"run_id":m["id"],
                              "run_attempt":m["run_attempt"],"head":m["head_sha"]})
        diagnostic["post_cutoff"]+=1
        root=sha(ident)
        if root in train_roots or root in seen:
            diagnostic["duplicates"]+=1;continue
        seen.add(root)
        reads+=1
        try:v=t.version(ident)
        except ValueError:
            diagnostic["version_unavailable"]+=1;continue
        if v in train_versions:
            diagnostic["known_version"]+=1;continue
        reads+=1
        jobs=gh_read(f"repos/{repo}/actions/runs/{ident['run']}/attempts/{ident['attempt']}/jobs?per_page=50")
        if not isinstance(jobs,dict) or not isinstance(jobs.get("jobs"),list) or jobs.get("total_count")!=len(jobs["jobs"]) or len(jobs["jobs"])>50:
            diagnostic["job_list_unavailable"]+=1;continue
        local=[];keys=set()
        for job in jobs["jobs"]:
            if job.get("run_id")!=ident["run"] or job.get("status")!="completed":continue
            for step in job.get("steps") or []:
                target=step.get("conclusion")
                if target not in t.LABEL or step.get("status")!="completed":continue
                ids=t.feature(workflow,job["name"],step["name"])
                if ids is None:continue
                if len(ids)>budget_cap:observed_over_cap.add(sha(ids))
                if len(ids)>ctx:continue
                key=sha([ids,target])
                if key in keys:continue
                keys.add(key)
                local.append({"root":root,"feature":ids,"target":target})
        if not local or len(local)>256:
            diagnostic["no_eligible_features"]+=1;continue
        diagnostic["accepted"]+=1
        runs.append({"identity":ident,"root":root,"workflow_blob":v,"created_at":m["created_at"],
                     "jobs_observation_sha256":sha(jobs),"rows":len(local)})
        rows.extend(local)
    counts=Counter(r["target"] for r in rows)
    if len(runs)<MIN_RUNS or any(counts[c]<MIN_PER_CLASS for c in t.LABEL):
        report={"schema":"janus.live_experience.prospective_hold.v1",
                "plan":plan["sha256"],"result":result["sha256"],"publication":publication,
                "cutoff_utc":cutoff.isoformat(),"candidate_cutoff_utc":candidate_cutoff.isoformat(),
                "collection_policy":POLICY_ID,"collection_precommit":precommit,"run":os.environ["GITHUB_RUN_ID"],
                "counts":dict(counts),"admitted_runs":len(runs),"required_runs":MIN_RUNS,
                "required_per_class":MIN_PER_CLASS,"coverage":coverage,
                "network_reads":reads,"excluded":excluded,
                "status":"HOLD_FUTURE_COHORT","independent_exam":False,
                "production_promotion":False,"authority":False,"gradient_updates_new":0,"gs_delta":0}
        t.write(t.ROOT/("exam-hold-"+os.environ["GITHUB_RUN_ID"]+".json"),report)
        print("LIVE_EXAM HOLD_FUTURE_COHORT",len(runs),dict(counts))
        print("LIVE_EXAM_COVERAGE",json.dumps(coverage,sort_keys=True),flush=True)
        return
    majority=max(t.LABEL,key=lambda c:plan["row_counts"][c])
    paired=[]
    parent_ctx=models["FROZEN"].config.context_length
    for index,r in enumerate(rows):
        freq=plan["train_feature_frequencies"].get(sha(r["feature"]),{})
        r["MAJORITY"]=majority
        r["FREQUENCY"]=max(t.LABEL,key=lambda c:freq.get(c,0)) if freq else majority
        for name,model in models.items():
            if name=="EXPERIENCE" and elastic is not None and len(r["feature"])>parent_ctx:continue
            r[name]=predict(model,r["feature"][-model.config.context_length:])
        if elastic is not None:
            model=models["EXPERIENCE"]
            if len(r["feature"])>parent_ctx:
                full=r["feature"];fixed=full[-parent_ctx:]
                # Alternate timing order; warm both paths on first real row.
                if not paired:predict(model,full);predict(model,fixed)
                values={}
                for name,ids in ((("full",full),("fixed",fixed)) if index%2==0 else (("fixed",fixed),("full",full))):
                    values[name]=timed_predict(model,ids)
                r["EXPERIENCE"]=values["full"][0]
                paired.append({"root":r["root"],"feature_key":sha(full),"tokens":len(full),
                               "target":r["target"],"full":values["full"][0],"fixed":values["fixed"][0],
                               "full_cpu_ns":values["full"][1],"fixed_cpu_ns":values["fixed"][1],
                               "full_wall_ns":values["full"][2],"fixed_wall_ns":values["fixed"][2]})
            r["EXPERIENCE_FIXED_WINDOW"]=predict(model,r["feature"][-elastic["protected_context"]:])
    keys=[*arm_names,"FROZEN","MAJORITY","FREQUENCY"]
    if elastic is not None:keys.append("EXPERIENCE_FIXED_WINDOW")
    metrics={key:metric(rows,key) for key in keys}
    long_rows=[r for r in rows if elastic is not None and len(r["feature"])>elastic["protected_context"]]
    long_counts=Counter(r["target"] for r in long_rows)
    context_exam={"enabled":elastic is not None,"extended_rows":len(long_rows),"extended_class_counts":dict(long_counts),
                  "extended_metrics":{key:metric(long_rows,key) for key in keys} if all(long_counts[c]>0 for c in t.LABEL) else None,
                  "comparison":"SAME_TRAINED_EXPERIENCE_MODEL_FULL_VS_SUFFIX__NOT_FIXED_TRAINING_ABLATION"}
    budget=None
    if elastic is not None:
        budget=recommend_budget(previous_cap=budget_cap,inherited_context=parent_ctx,rows=paired,
                                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                observed_over_cap=len(observed_over_cap))
        budget["measurement_scope"]="PAIRED_REAL_PROSPECTIVE_CPU_AND_WALL__PROCESS_RSS_HIGH_WATER"
        print("LIVE_ARCUS_BUDGET_RECOMMENDATION",json.dumps(budget,sort_keys=True),flush=True)
    # This is a prospective measurement, not independent MAAT attestation.
    t.write(t.ROOT/"exam.json",{"schema":"janus.live_experience.prospective_observation.v1",
        "plan":plan["sha256"],"result":result["sha256"],"publication":publication,
        "cutoff_utc":cutoff.isoformat(),"candidate_cutoff_utc":candidate_cutoff.isoformat(),
                "collection_policy":POLICY_ID,"collection_precommit":precommit,"exam_run":os.environ["GITHUB_RUN_ID"],
        "source_runs":runs,"network_reads":reads,"counts":dict(counts),"rows":rows,"metrics":metrics,"excluded":excluded,"coverage":coverage,
        "context_exam":context_exam,"budget_recommendation":budget,"budget_paired_rows":paired,
        "status":"PROSPECTIVE_MEASURED__INDEPENDENT_MAAT_REVIEW_HOLD",
        "independent_exam":False,"production_promotion":False,"authority":False,
        "complete_cycles_credited":0,"gradient_updates_new":0,"gs_delta":0})
    print("LIVE_EXAM PROSPECTIVE_MEASURED",json.dumps(metrics,sort_keys=True))
if __name__=="__main__":main()
