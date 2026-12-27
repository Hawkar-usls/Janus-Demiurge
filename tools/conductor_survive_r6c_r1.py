"""Fresh matched SURVIVE R6C experiment in the existing hereditary Conductor.
Plan publication and actual execution are separate cycles. No native promotion.
"""
import copy
import gzip
import hashlib
import json
import math
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path

from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from tools import conductor_hereditary_successor_r1 as s

ROOT=lane.STATE/"SURVIVE_PARETO_R6C"
ARMS=("FIXED","ADAPTIVE","PARETO")
STEPS=6
MAX_SEARCH_EVALS=10
RISK=.0005
need=s.need


def validate_partitions(memory,old_held,historical,fit,validation,held):
    """Unique source, feature, task and commit lineage across new partitions."""
    need((len(memory),len(fit),len(validation),len(held))==(8,6,2,4),"R6C_COHORT_SIZE")
    for rows,count in ((fit,3),(validation,1),(held,2)):
        need(all(sum(r["target"]==label for r in rows)==count for label in g1.LABELS),
             "R6C_BALANCE")
    past=[*memory,*old_held,*historical]
    new=[*fit,*validation,*held]
    for key in ("root","task","feature_sha256"):
        values=[r[key] for r in new]
        need(len(set(values))==len(values) and not set(values)&{r[key] for r in past},
             "R6C_PARTITION_OVERLAP")
    def source(r):
        return r["identity"]["repository"],r["identity"]["head"]
    heads=[source(r) for r in new]
    need(len(set(heads))==len(heads) and not set(heads)&{source(r) for r in past},
         "R6C_COMMIT_OVERLAP")
    need(len({(r["identity"]["repository"],r["identity"]["workflow"]) for r in new})>=2,
         "R6C_WORKFLOW_DIVERSITY")


def task_acquisition(baseline, candidate, old, retained):
    """Source-free local task diagnostic, separate from NLL and MAAT.
    
    Report actual decision correctness by class and individually lost skills.
    This same-author held split is NOT a prospective independent exam.
    """
    def indexed(score):
        result={}
        for row in score["per_group"]:
            key=(row["root"],row["task"],row["target"])
            need(key not in result and key[2] in g1.LABELS
                 and row["prediction"] in g1.LABELS,"R6C_DECISION_IDENTITY")
            result[key]=row["prediction"]==key[2]
        return result
    b,c,o,r=map(indexed,(baseline,candidate,old,retained))
    need(set(b)==set(c) and set(o)==set(r) and bool(b) and bool(o)
         and not set(b)&set(o),"R6C_DECISION_PARTITION")
    classes={}
    for label in g1.LABELS:
        keys=[k for k in b if k[2]==label]
        need(bool(keys),"R6C_DECISION_CLASS")
        classes[label]={"total":len(keys),"parent_correct":sum(b[k] for k in keys),
                        "candidate_correct":sum(c[k] for k in keys)}
    gained=sum(not b[k] and c[k] for k in b)
    lost_fresh=sum(b[k] and not c[k] for k in b)
    lost_old=sum(o[k] and not r[k] for k in o)
    return {"scope":"SOURCE_FREE_LOCAL_DECISION_DIAGNOSTIC__NOT_INDEPENDENT_MAAT",
            "parent_correct":sum(b.values()),"candidate_correct":sum(c.values()),
            "held_total":len(b),"new_correct":gained,"lost_held":lost_fresh,
            "lost_previous":lost_old,"classes":classes,
            "functional_gain_local":bool(gained>0 and lost_fresh==0 and lost_old==0
                                         and all(v["candidate_correct"]>0 for v in classes.values())),
            "independent_exam":False}


def matched_effects(results, arms_to_compare=ARMS):
    """Per-agent evidence only after all held evaluations. Never selects a child."""
    report={}
    for agent,arms in results.items():
        control=arms["FIXED"]
        parent=control["parent_held"]
        fixed=control["current_held"]
        def keys(score):
            return [(v["root"],v["task"],v["target"]) for v in score["per_group"]]
        expected=keys(parent)
        need(len(expected)==len(set(expected))==4 and
             all(sum(k[2]==label for k in expected)==2 for label in g1.LABELS),
             "R6C_EFFECT_COHORT")
        report[agent]={}
        for arm in arms_to_compare:
            row=arms[arm]
            score=row["current_held"]
            need(row["parent_held"]==parent and keys(score)==expected,
                 "R6C_EFFECT_PAIR")
            acquisition=row["task_acquisition"]
            report[agent][arm]={
                "nll_gain_vs_parent":parent["mean"]-score["mean"],
                "nll_gain_vs_fixed":fixed["mean"]-score["mean"],
                "held_groups_improved_vs_parent":sum(
                    c["nll"]<p["nll"] for c,p in zip(score["per_group"],parent["per_group"],strict=True)),
                "local_dual_pass":row["local_dual_pass"],
                "functional_gain_local":acquisition["functional_gain_local"],
                "new_correct":acquisition["new_correct"],
                "lost_held":acquisition["lost_held"],
                "lost_previous":acquisition["lost_previous"]}
    return {"scope":"PAIRED_LOCAL_DIAGNOSTIC_ONLY","agents":report,
            "independent_exam":False,"production_promotion":False,"authority":False}


def historical_inputs(parent_result,frozen):
    p=lane.published(g1.ROOT/"plan.json")
    q=lane.published(s.ROOT/"plan.json")
    d=frozen["sha256"]
    r5root=lane.STATE/"SURVIVE_GENERALIZATION_R5"/d
    adaptive_path=lane.STATE/"SURVIVE_SELECTIVE_META_R6B"/d/"result.json"
    fixed_path=lane.STATE/"SURVIVE_FIXED_META_CONTROL_R6B"/d/"result.json"
    if not all(x.is_file() for x in (r5root/"result.json",adaptive_path,fixed_path)):
        return None
    r5=lane.published(r5root/"result.json")
    a,b=lane.published(adaptive_path),lane.published(fixed_path)
    for x in (parent_result,frozen,p,q,r5,a,b):
        lane.verify(x)
    need(q["sha256"]==frozen["plan"] and p["sha256"]==q["parent_plan"]
         and parent_result["sha256"]==q["parent_result"]==frozen["parent_result"]
         and all(x["source_g2"]==d and x["authority"] is False
                 and x["production_promotion"] is False for x in (r5,a,b))
         and b["source_r6b"]==a["sha256"] and b["matched_control"] is True
         and set(q["agents"])==set(a["agents"])==set(b["agents"])==set(r5["agents"])
         and len(q["agents"])==2,"R6C_HISTORY_BIND")
    return p,q,r5,r5root,a,b,fixed_path


def cutoff_for(path,t):
    commits=t.git("log","--diff-filter=A","--format=%H","HEAD","--",str(path)).decode().splitlines()
    need(len(commits)==1,"R6C_SOURCE_PUBLICATION")
    commit=commits[0]
    need(t.git("rev-parse",commit+":"+str(path))==t.git("rev-parse","HEAD:"+str(path)),
         "R6C_FROZEN_RECEIPT")
    return commit,t.utc(t.git("show","-s","--format=%cI",commit).decode().strip())


def validate_sources(rows,cutoff,encoding,context,t):
    from tools.conductor_live_experience_intake_r1 import validate_candidate
    times=[]
    for row in rows:
        obj=lane.published(lane.STATE/"LIVE_EXPERIENCE_INTAKE_R1"/"candidates"/(row["root"]+".json"))
        validate_candidate(obj,row["root"])
        matches=[x for x in obj["tasks"] if x["task_id"]==row["task"]]
        need(len(matches)==1 and obj["sha256"]==row["receipt"]
             and obj["identity"]==row["identity"]
             and obj["run_metadata"]["conclusion"]==row["target"]==matches[0]["observed_target"],
             "R6C_REAL_TASK_BIND")
        task=matches[0]["input"]
        feature,_=g1.encode_feature(obj["identity"]["workflow"],task["job"],task["step"],t,encoding)
        need(feature is not None and feature==row["feature"] and len(feature)<=context
             and lane.digest(feature)==row["feature_sha256"],"R6C_REAL_FEATURE_BIND")
        stamp=t.utc(obj["run_metadata"]["created_at"])
        need(stamp>cutoff,"R6C_STALE_EVENT")
        times.append(stamp)
    return times


def run(parent_result,frozen,*,role="plan",agent=None,arm=None):
    from tools import conductor_live_experience_train_r1 as t
    need(os.environ.get("GITHUB_ACTIONS")=="true"
         and os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT")=="1"
         and os.environ.get("GITHUB_JOB")=={"plan":"conduct","admit":"admit","worker":"worker","collect":"collect"}[role],
         "R6C_EXECUTION_SCOPE")
    inputs=historical_inputs(parent_result,frozen)
    if inputs is None:
        print("SURVIVE_R6C HOLD_HISTORICAL_CUSTODY",flush=True);return
    p,q,r5,r5root,a,b,fixed_path=inputs
    directory=ROOT/frozen["sha256"]/b["sha256"]
    plan_path=directory/"plan.json"
    dest=directory/"comparison"
    commit,cutoff=cutoff_for(fixed_path,t)
    past=[*p["train"],*p["held"],*q["train"],*q["held"]]
    encoding=p.get("feature_encoding",g1.VERBOSE_ENCODING)
    context=q["inherited_context"]
    if not plan_path.is_file():
        if role!="plan":
            print("SURVIVE_R6C HOLD_COMMITTED_PLAN",flush=True);return
        data=g1.source_rows(context,t,excluded={r["root"] for r in past},
            excluded_features={r["feature_sha256"] for r in past},after=cutoff,encoding=encoding,
            excluded_heads={(r["identity"]["repository"],r["identity"]["head"]) for r in past})
        if data is None:
            print("SURVIVE_R6C HOLD_FRESH_MATCHED_COHORT",flush=True);return
        queue,train,held=data
        validation=[next(r for r in train if r["target"]==label) for label in g1.LABELS]
        fit=[r for r in train if r not in validation]
        validate_partitions(p["train"],p["held"],q["train"]+q["held"],fit,validation,held)
        stamps=validate_sources(fit+validation+held,cutoff,encoding,context,t)
        need(max(stamps[:8])<min(stamps[8:]),"R6C_TIME_SPLIT")
        directory.mkdir(parents=True,exist_ok=True)
        plan=g1.save_json(plan_path,{"schema":"janus.survive.r6c.fresh.plan.v1",
            "source_g1":parent_result["sha256"],"source_g2":frozen["sha256"],
            "source_r5":r5["sha256"],"source_adaptive":a["sha256"],"source_fixed":b["sha256"],
            "source_publication":commit,"queue":queue,"run":os.environ["GITHUB_RUN_ID"],
            "agents":q["agents"],"fit":fit,"validation":validation,"held":held,
            "arms":list(ARMS),"steps":STEPS,"risk":RISK,"lr":g1.LR,
            "max_search_evaluations_per_proposal":MAX_SEARCH_EVALS,
            "authority":False,"production_promotion":False,"independent_exam":False})
        print("SURVIVE_R6C PLAN_FROZEN_NEXT_CYCLE",plan["sha256"],flush=True);return
    plan=lane.published(plan_path);lane.verify(plan)
    need(plan["schema"]=="janus.survive.r6c.fresh.plan.v1"
         and plan["source_g1"]==parent_result["sha256"] and plan["source_g2"]==frozen["sha256"]
         and plan["source_r5"]==r5["sha256"] and plan["source_adaptive"]==a["sha256"]
         and plan["source_fixed"]==b["sha256"] and plan["source_publication"]==commit
         and plan["agents"]==q["agents"] and plan["arms"]==list(ARMS)
         and plan["steps"]==STEPS and plan["risk"]==RISK==g1.RISK and plan["lr"]==g1.LR
         and plan["max_search_evaluations_per_proposal"]==MAX_SEARCH_EVALS
         and plan["authority"] is False and plan["production_promotion"] is False
         and plan["independent_exam"] is False and plan["run"]!=os.environ["GITHUB_RUN_ID"],
         "R6C_PLAN_BIND")
    if (dest/"result.json").is_file():
        receipt=lane.published(dest/"result.json");lane.verify(receipt)
        need(receipt["plan"]==plan["sha256"] and receipt["authority"] is False,"R6C_RESULT_BIND")
        print("SURVIVE_R6C EXISTING_NO_REPEAT",receipt["sha256"],flush=True);return
    need(not dest.exists(),"R6C_PARTIAL_RESULT")
    fit,validation,held=(plan[k] for k in ("fit","validation","held"))
    validate_partitions(p["train"],p["held"],q["train"]+q["held"],fit,validation,held)
    stamps=validate_sources(fit+validation+held,cutoff,encoding,context,t)
    need(max(stamps[:8])<min(stamps[8:]),"R6C_TIME_SPLIT")
    jobs=task_matrix(plan["agents"])
    if role=="plan":
        print("SURVIVE_R6C HANDOFF_TO_INDEPENDENT_WORKERS",plan["sha256"],flush=True);return
    workers=directory/"workers"
    def complete(task):
        return (workers/(task["agent"]+"-"+task["arm"])/"receipt.json").is_file()
    missing=[task for task in jobs if not complete(task)]
    if role=="admit":
        return {"include":missing,"collect":not missing or bool(missing),"directory":directory.as_posix(),
                "plan":plan["sha256"]}
    if role=="worker":
        need({"agent":agent,"arm":arm} in jobs,"R6C_WORKER_ID")
        if complete({"agent":agent,"arm":arm}):
            print("R6C WORKER_ALREADY_COMPLETE",agent,arm,flush=True);return
        return execute(parent_result,frozen,p,q,r5,r5root,plan,dest,t,task=(agent,arm))
    need(role=="collect","R6C_ROLE")
    if missing:
        print("R6C HOLD_MISSING_WORKERS",missing,flush=True)
        return "HOLD_MISSING_WORKERS"
    return execute(parent_result,frozen,p,q,r5,r5root,plan,dest,t,collect=True)


def task_matrix(agents, arms=ARMS):
    need(len(agents)==2 and len(set(agents))==2
         and set(agents)=={"SCOUT_DEMIHEAD_08","SCOUT_INAIHR_03"},"R6C_TASK_AGENT")
    need(tuple(arms) in (ARMS, ("FIXED","ADAPTIVE")),"SURVIVE_TASK_ARMS")
    return [{"agent":a,"arm":arm} for a in agents for arm in arms]


def execute(parent_result,frozen,p,q,r5,r5root,plan,dest,t,*,task=None,collect=False,experiment="R6C"):
    need((task is not None)!=collect,"R6C_MESH_MODE")
    need(experiment in ("R6C","R7","R8"),"SURVIVE_EXPERIMENT")
    fresh_pair=experiment in ("R7","R8")
    arms=("FIXED","ADAPTIVE") if fresh_pair else ARMS
    need(tuple(plan["arms"])==arms,"SURVIVE_PLAN_ARMS")
    if fresh_pair:
        from tools import survive_fresh_paired_r7 as r7
        need(plan["method"]==r7.METHOD,"R7_CLASS_OBJECTIVE_BIND")
        paired=r7.paired_schedule(plan["fit"])
        need(plan["paired_fit_roots"]==[[row["root"] for row in pair] for pair in paired],"R7_PAIR_EXECUTION_BIND")
    worker_schema=f"janus.survive.{experiment.lower()}.worker.v1"
    result_schema=f"janus.survive.{experiment.lower()}.fresh.result.v1"
    import torch
    import torch.nn.functional as F
    from janus_model import train_registry as n
    from janus_model.extensions import native_continuity as c,native_portable as portable
    from tools import native_causal_gradient_r60 as gradient
    from tools import survive_pareto_r6c as pareto
    from tools.native_selective_plasticity_r65g import save_research_state
    from tools.demiurge_agent_r53 import tensors
    champion=t.filehash(t.PARENT)
    recovery,feedback=g1.published_recovery()
    need(recovery is not None and recovery["sha256"]==p["recovery"]
         and feedback["sha256"]==p["g4_feedback"],"R6C_RECOVERY")
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="survive-r6c-") as tmp:
        work=Path(tmp);stage=work/"comparison";stage.mkdir()
        bases=g1.historical_models(recovery,work,n)
        elastic=p.get("elastic_context")
        if elastic is not None:
            inherited=min(recovery["agents"][a]["configuration"]["context_length"] for a in q["agents"])
            probe=torch.tensor([p["train"][0]["feature"][:inherited]],dtype=torch.long)
            for a in q["agents"]:
                need(tensors(bases[a])==elastic["agents"][a]["historical_tensor"],"R6C_ELASTIC_PARENT")
                bases[a],_=t.elastic_parent(bases[a],probe,q["inherited_context"])
                need(tensors(bases[a])==p["parent_tensors"][a]==elastic["agents"][a]["candidate_tensor"],
                     "R6C_ELASTIC_BIND")
        def objective(m,row):
            x=torch.tensor([row["feature"]],dtype=torch.long)
            y=torch.tensor([int(row["target"]=="failure")])
            z,_=m(x)
            logits=z[:,-1,[t.LABEL["success"],t.LABEL["failure"]]]
            return logits,F.cross_entropy(logits,y)
        def pair_objective(m,rows):
            values=[objective(m,x) for x in rows]
            logits=torch.cat([z for z,_ in values],dim=0)
            losses=torch.stack([loss for _,loss in values])
            # Smooth worst-class NLL; both arms use the same fit-only objective.
            return logits,torch.logsumexp(losses,dim=0)-math.log(len(rows))
        @torch.no_grad()
        def pair_score(m,rows):
            m.eval()
            return float(pair_objective(m,rows)[1])
        @torch.no_grad()
        def evaluate(m,rows):
            m.eval()
            values=[]
            for r in rows:
                logits,loss=objective(m,r)
                prediction=("success","failure")[int(logits.argmax(dim=-1).item())]
                values.append({"root":r["root"],"task":r["task"],"target":r["target"],
                               "nll":float(loss),"prediction":prediction})
            need(all(math.isfinite(v["nll"]) and v["nll"]>=0 for v in values),"R6C_NLL")
            return {"per_group":values,"mean":math.fsum(v["nll"] for v in values)/len(values)}
        def scores(m,rows):
            return [v["nll"] for v in evaluate(m,rows)["per_group"]]
        # Use the historical corpus, not today's changing README/docs.
        source,_=cutoff_for(s.ROOT/"plan.json",t)
        own,docs=t.own_streams(work,ref=source)
        if docs!=q["documents"]:
            own,docs=t.own_streams(work,ref=source+"^")
        need(docs==q["documents"],"R6C_PROTECTED_CORPUS")
        anchor_tokens=n.tokens(n.DEFAULT_ANCHOR)
        def protected(m):
            return {"own":t.fixed_eval(m,own[1],min(128,q["inherited_context"]),g1.SEED+1),
                    "anchor":t.fixed_eval(m,anchor_tokens,min(128,q["inherited_context"]),g1.SEED+1)}
        prepared={}
        for a in q["agents"]:
            rec=q["parents"][a]
            original=parent_result["agents"][a]["arms"][rec["arm"]]
            archive=g1.ROOT/(a+"-"+rec["arm"]+".continuity.json.gz")
            need(original["archive"]==archive.name and original["restore_verified"] is True
                 and original["protected_no_harm"] is True and original["optimizer_steps"]==g1.STEPS
                 and rec["tensor"]==original["tensor"] and rec["manifest"]==original["manifest_sha256"]
                 and rec["archive_sha256"]==original["archive_sha256"]
                 and not archive.is_symlink() and 0<archive.stat().st_size<=g1.CAP
                 and hashlib.sha256(archive.read_bytes()).hexdigest()==rec["archive_sha256"]
                 and t.git("rev-parse",q["parent_publication"]+":"+str(archive))==t.git("rev-parse","HEAD:"+str(archive)),
                 "R6C_PARENT_ARCHIVE")
            with gzip.open(archive,"rb") as f:raw=f.read(c.MAX_FILE+1)
            need(0<len(raw)<=c.MAX_FILE,"R6C_PARENT_SIZE")
            directory=work/(a+"-parent");directory.mkdir()
            (directory/"latest.json").write_bytes(raw)
            ident=json.loads(raw)["manifest"]["identity"]
            need(ident["agent"]==a and ident["arm"]==rec["arm"] and ident["plan"]==p["sha256"]
                 and ident["config"]==bases[a].config.to_dict()
                 and ident["parent"]==p["parent_checkpoints"][a]
                 and ident["steps"]==g1.STEPS and ident["optimizer_step_offset"]==0,
                 "R6C_PARENT_IDENTITY")
            previous=r5["agents"][a];ref=previous["protection_capsule"]
            need(ref["identity"]["agent"]==a and ref["identity"]["parent_tensor"]==rec["tensor"]
                 and ref["identity"]["parent_manifest"]==rec["manifest"]
                 and ref["identity"]["child_manifest"]==previous["manifest_sha256"]
                 and ref["identity"]["child_tensor"]==previous["tensor"]
                 and ref["identity"]["fit_sha256"]==lane.digest(p["train"]),"R6C_MAP_BIND")
            meta,method=s.survive_restore_protection(r5root/ref["directory"],ref)
            need(meta["origin"]=="ORIGINAL_R5_RUNTIME" and meta["state"]["risk"]==RISK,
                 "R6C_ORIGINAL_MAPS")
            prepared[a]=(directory,ident,rec,method,meta)
        def restore(a):
            directory,ident,rec,method,meta=prepared[a]
            model=copy.deepcopy(bases[a]);opt=torch.optim.AdamW(model.parameters(),lr=g1.LR,weight_decay=.01)
            gen=torch.Generator()
            c.restore(directory,ident,rec["manifest"],model,opt,gen)
            saved,_=c.read(directory,ident,rec["manifest"])
            actual=opt.state_dict();expected=saved["optimizer"]
            need(tensors(model)==rec["tensor"] and actual["param_groups"]==expected["param_groups"]
                 and set(actual["state"])==set(expected["state"])
                 and all(set(actual["state"][i])==set(v) and
                    all(torch.equal(actual["state"][i][k],x) for k,x in v.items())
                    for i,v in expected["state"].items())
                 and random.getstate()==saved["python_rng"] and torch.equal(torch.get_rng_state(),saved["torch_rng"])
                 and torch.equal(gen.get_state(),saved["batch_rng"])
                 and all(torch.equal(v,method["anchor"][k]) for k,v in model.named_parameters()),
                 "R6C_EXACT_PARENT")
            return model,opt,gen
        def exact(rows,expected):
            return {(v["root"],v["task"],v["target"]):v["nll"].hex() for v in rows}==expected
        def indexed(rows):
            return {(v["root"],v["task"],v["target"]):v["nll"].hex() for v in rows}
        selected=None
        for threads in (2,1):
            for mkldnn in (True,False):
                for fast in (True,False):
                    torch.set_num_threads(threads);torch.backends.mkldnn.enabled=mkldnn
                    torch.backends.mha.set_fastpath_enabled(fast)
                    okay=True
                    for a in q["agents"]:
                        m,opt,g=restore(a)
                        ctrl=frozen["agents"][a]["arms"]["OWN"]
                        historical={(v["root"],v["task"],v["target"]):v["parent_nll"].hex()
                                    for v in ctrl["survive_retention"]["rows"]}
                        expected=indexed(q["frozen_parent_held_diagnostic"][a]["per_group"])
                        okay=okay and all(exact(evaluate(m,rows)["per_group"],reference)
                            for rows,reference in ((p["held"],historical),(q["held"],expected)) for _ in range(2))
                        del m,opt,g
                    if okay:
                        selected={"threads":threads,"mkldnn":mkldnn,"mha_fastpath":fast};break
                if selected:break
            if selected:break
        if selected is None:
            print("SURVIVE_R6C HOLD_NO_EXACT_RUNTIME",c.fingerprint()["cpu"].get("model name"),flush=True)
            return "HOLD_NO_EXACT_RUNTIME"
        results={a:{} for a in q["agents"]}
        # Fresh held rows are not evaluated by any worker.
        for a in (() if collect else (task[0],)):
            directory,ident,rec,method,meta=prepared[a]
            normalized={}
            for kind in ("fisher","mas"):
                normalized[kind]={k:(v/float(v.mean())).clamp(max=10.) if float(v.mean())>0 else torch.zeros_like(v)
                                  for k,v in method[kind].items()}
            for arm in (task[1],):
                wall_started=time.time_ns()
                started=time.process_time_ns()
                m,opt,g=restore(a)
                initial=scores(m,p["train"]);v_initial=scores(m,plan["validation"])
                need(initial==meta["state"]["initial_fit"],"R6C_MAP_FIT")
                layers={k:{"fisher":1.,"mas":1.} for k in gradient.groups(m)}
                ceiling=.5;trace=[];observations=[]
                for i,row in enumerate(plan["fit"],1):
                    pair=paired[i-1] if fresh_pair else None
                    previous=scores(m,p["train"]);current=pair_score(m,pair) if fresh_pair else evaluate(m,[row])["mean"]
                    v_previous=scores(m,plan["validation"])
                    with torch.random.fork_rng(devices=[]):
                        m.eval();params=list(m.named_parameters())
                        refs=[{k:v.detach() for (k,_),v in zip(params,torch.autograd.grad(
                            objective(m,r)[1],[v for _,v in params]),strict=True)} for r in p["train"]]
                    class_refs=[{k:sum(refs[j][k] for j,r in enumerate(p["train"]) if r["target"]==label)/4
                                 for k,_ in params} for label in g1.LABELS]
                    obs={}
                    def propose():
                        m.train()
                        z,loss=pair_objective(m,pair) if fresh_pair else objective(m,row)
                        def hook(model):
                            s.survive_layer_pcgrad(model,class_refs,gradient,obs)
                            opt.param_groups[0]["lr"]=s.survive_adaptive_lr(
                                -1. if obs["atlas_projection"]["conflict"] else 0.,g1.LR)
                        try:
                            obs["loss"]=float(n.maat_guarded_step(m,opt,z,loss,i,
                                training_identity=lane.digest({"plan":plan["sha256"],"agent":a,"arm":arm}),
                                gradient_transform=hook))
                        finally:opt.param_groups[0]["lr"]=g1.LR
                    def fit_scores():
                        return scores(m,p["train"]),pair_score(m,pair) if fresh_pair else evaluate(m,[row])["mean"]
                    # Equal per-ordinal stochastic stream across arms; rejected steps
                    # restore the sampler, AdamW, model and Python/PyTorch RNG.
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(g1.SEED+i)
                        out=pareto.step(m,opt,g,propose,anchor=method["anchor"],importance=method["combined"],
                            normalized=normalized,layer_state=layers,group_refs=refs,gradient=gradient,
                            evaluate_fit=fit_scores,evaluate_validation=lambda:scores(m,plan["validation"]),
                            initial=initial,previous=previous,current_before=current,
                            validation_initial=v_initial,validation_previous=v_previous,ceiling=ceiling,mode=arm)
                    layers=out["layer_state_next"];ceiling=out["ceiling_next"]
                    need(out["protection"]["search_evaluations"]<=MAX_SEARCH_EVALS,"R6C_SEARCH_BOUND")
                    if out["accepted"]:
                        trace.append({"step":len(trace)+1,"batch_sha256":lane.digest(pair if fresh_pair else row),"loss_hex":obs["loss"].hex()})
                    observations.append({"ordinal":i,"root":row["root"],"proposal":obs,"outcome":out,**({"fit_pair_roots":[x["root"] for x in pair]} if fresh_pair else {})})
                final=scores(m,p["train"])
                accepted=len(trace)
                need(all(y<=x for x,y in zip(initial,final,strict=True))
                     and all(int(v["step"].item())==g1.STEPS+accepted for v in opt.state.values())
                     and (tensors(m)!=rec["tensor"] if accepted else tensors(m)==rec["tensor"]),
                     "R6C_FINAL_STATE")
                identity={"plan":plan["sha256"],"agent":a,"arm":arm,"parent":rec["tensor"],
                          "parent_manifest":rec["manifest"],"source_protection_manifest":meta["sha256"]}
                state={"model":dict(m.state_dict()),"optimizer":opt.state_dict(),"python_rng":random.getstate(),
                       "torch_rng":torch.get_rng_state(),"batch_rng":g.get_state(),"trace":trace,
                       "method":{"layers":layers,"ceiling":ceiling,"proposals":STEPS}}
                name=a+"-"+arm
                custody=save_research_state(stage,name,identity,state)
                results[a][arm]={"accepted":accepted,"rejected":STEPS-accepted,"tensor":tensors(m),
                    "search_evaluations":sum(v["outcome"]["protection"]["search_evaluations"] for v in observations),
                    "memory_gradient_evaluations":8*STEPS,"cpu_ns":time.process_time_ns()-started,
                    "observations":observations,"archive":custody,"name":name}
                del m,opt,g
        if task is not None:
            a,arm=task
            row=results[a][arm]
            need(t.filehash(t.PARENT)==champion,"R6C_NATIVE_UNCHANGED")
            # Read-only aperture witness. No R6C arm, threshold or optimizer changes.
            from tools import survive_adaptive_aperture_r1 as aperture
            shadow=aperture.proposal(aperture.Aperture())
            receipt=g1.save_json(stage/"receipt.json",{"schema":worker_schema,
                "plan":plan["sha256"],"agent":a,"arm":arm,"source_g2":frozen["sha256"],
                "run":os.environ["GITHUB_RUN_ID"],"runner":os.environ.get("RUNNER_NAME"),
                "source_code":t.git("rev-parse","HEAD").decode().strip(),
                "runtime":c.fingerprint(),"runtime_profile":selected,
                "training_started_ns":wall_started,"training_finished_ns":time.time_ns(),
                "result":row,"adaptive_aperture_shadow":shadow,"authority":False,"production_promotion":False,
                "independent_exam":False})
            target=dest.parent/"workers"/row["name"]
            publish_directory(stage,target)
            print("SURVIVE_"+experiment+" WORKER_COMPLETE",a,arm,receipt["sha256"],flush=True);return

        # Gather separately published immutable archives before any held evaluation.
        workers=dest.parent/"workers"
        worker_receipts=[]
        import shutil
        for job in task_matrix(q["agents"],arms):
            a,arm=job["agent"],job["arm"];name=a+"-"+arm
            source=workers/name
            obj=lane.published(source/"receipt.json");lane.verify(obj)
            need(obj["schema"]==worker_schema and obj["plan"]==plan["sha256"]
                 and obj["source_g2"]==frozen["sha256"] and obj["agent"]==a and obj["arm"]==arm
                 and obj["authority"] is False and obj["production_promotion"] is False
                 and obj["independent_exam"] is False and obj["runtime_profile"]==selected,
                 "R6C_WORKER_BIND")
            row=obj["result"]
            need(row["name"]==name and row["accepted"]+row["rejected"]==STEPS
                 and row["archive"]["exact_roundtrip"] is True
                 and row["search_evaluations"]<=STEPS*MAX_SEARCH_EVALS,
                 "R6C_WORKER_RESULT")
            for filename in (name+".json",name+".bin.gz"):
                artifact=source/filename
                need(not artifact.is_symlink() and 0<artifact.stat().st_size<=16_000_000,
                     "R6C_WORKER_ARTIFACT")
                need(t.git("hash-object",str(artifact))==t.git("rev-parse","HEAD:"+str(artifact)),
                     "R6C_WORKER_COMMITTED")
                shutil.copy2(artifact,stage/filename)
            need(t.filehash(stage/(name+".bin.gz"))==row["archive"]["archive_sha256"],
                 "R6C_WORKER_ARCHIVE_SHA")
            results[a][arm]=row
            worker_receipts.append({"agent":a,"arm":arm,"receipt":obj["sha256"],"run":obj["run"],
                "runner":obj["runner"],"runtime":obj["runtime"],
                "training_started_ns":obj["training_started_ns"],"training_finished_ns":obj["training_finished_ns"]})
        # Research-only replay of sealed candidates and matched parent on fresh held.
        for a in q["agents"]:
            m,opt,g=restore(a)
            baseline=evaluate(m,plan["held"]);old=evaluate(m,p["held"]);protection=protected(m)
            for arm in arms:
                row=results[a][arm];name=row["name"]
                meta=json.loads((stage/(name+".json")).read_bytes())
                raw=gzip.decompress((stage/(name+".bin.gz")).read_bytes())
                expected_parent=prepared[a][2]
                need(portable.verify(meta) and meta["sha256"]==row["archive"]["manifest"]
                     and meta["authority"] is False
                     and meta["identity"]=={"plan":plan["sha256"],"agent":a,"arm":arm,
                         "parent":expected_parent["tensor"],"parent_manifest":expected_parent["manifest"],
                         "source_protection_manifest":prepared[a][4]["sha256"]}
                     and portable.digest(raw)==meta["payload_sha256"]==row["archive"]["payload"],
                     "R6C_EXAM_ARCHIVE")
                state=portable.unpack(meta["tree"],raw)
                child=copy.deepcopy(m);child.load_state_dict(state["model"],strict=True)
                need(tensors(child)==row["tensor"],"R6C_EXAM_TENSOR")
                score=evaluate(child,plan["held"]);old_after=evaluate(child,p["held"])
                retention=s.survive_retention(old,old_after,RISK)
                acquisition=task_acquisition(baseline,score,old,old_after)
                after=protected(child);no_harm=all(after[k]<=protection[k]*(1+RISK) for k in protection)
                row.update(parent_held=baseline,current_held=score,retention=retention,
                           protected_before=protection,protected_after=after,protected_no_harm=no_harm,
                           task_acquisition=acquisition,
                           local_dual_pass=bool(row["accepted"]>0 and retention["passed"] and no_harm
                                                and score["mean"]<baseline["mean"]))
            for arm in arms:
                results[a][arm]["gain_vs_fixed"]=results[a]["FIXED"]["current_held"]["mean"]-results[a][arm]["current_held"]["mean"]
        need(t.filehash(t.PARENT)==champion,"R6C_NATIVE_UNCHANGED")
        receipt=g1.save_json(stage/"result.json",{"schema":result_schema,
            "plan":plan["sha256"],"source_g2":frozen["sha256"],"run":os.environ["GITHUB_RUN_ID"],
            "runtime":c.fingerprint(),"runtime_profile":selected,"agents":results,
            "worker_receipts":worker_receipts,"matched_effects":matched_effects(results,arms),
            "parallelism":overlap_witness(worker_receipts),
            "proposed_optimizer_steps":len(q["agents"])*len(arms)*STEPS,
            "gradient_updates_new":sum(v["accepted"] for rows in results.values() for v in rows.values()),
            "scope":"FRESH_SOURCE_BOUND_MATCHED_LOCAL_DIAGNOSTIC__INDEPENDENT_MAAT_REQUIRED",
            "authority":False,"production_promotion":False,"independent_exam":False,"gs_delta":0})
        # Immutable research-only shadow journal in the same sealed comparison.
        # R6C held outcomes cannot train the aperture; record provenance only.
        from tools import survive_adaptive_aperture_r1 as aperture
        shadow_inputs=[{"evidence_id":v["receipt"],"arm":v["arm"],
                        "accepted_steps":results[v["agent"]][v["arm"]]["accepted"],
                        "proposed_steps":STEPS} for v in worker_receipts]
        shadow=aperture.shadow_from_worker_receipts(shadow_inputs)
        g1.save_json(stage/"adaptive_aperture_shadow.json",{
            "schema":"janus.survive.adaptive.aperture.shadow.v1",
            "source_result":receipt["sha256"],
            "source_plan":plan["sha256"],
            "source_worker_receipts":worker_receipts,
            "shadow":shadow,
            "authority":False,"production_promotion":False,
            "independent_exam":False,"gs_delta":0})
        need(sum(x.stat().st_size for x in stage.iterdir())<=48*1024*1024,"R6C_ARCHIVE_BUDGET")
        publish_directory(stage,dest)
        print("SURVIVE_"+experiment+" MATCHED_COMPLETE",receipt["sha256"],flush=True)


def overlap_witness(receipts):
    # Cross-runner wall clocks provide observed overlap, not a speedup benchmark.
    events=[]
    for row in receipts:
        start,end=row["training_started_ns"],row["training_finished_ns"]
        need(type(start) is int and type(end) is int and 0<start<end,"R6C_WORKER_CLOCK")
        events.extend(((start,1),(end,-1)))
    active=peak=0
    for _,delta in sorted(events):
        active+=delta;peak=max(peak,active)
    return {"peak_overlapping_worker_intervals":peak,
            "clock_scope":"REPORTED_RUNNER_WALL_CLOCKS__NOT_SYNCHRONIZED_PROOF",
            "worker_count":len(receipts),"speedup":None}


def publish_directory(stage,dest):
    import shutil
    dest.parent.mkdir(parents=True,exist_ok=True)
    local=Path(tempfile.mkdtemp(prefix=".r6c-",dir=dest.parent))
    try:
        for x in stage.iterdir():shutil.copy2(x,local/x.name)
        need(not dest.exists(),"R6C_DUPLICATE_RESULT")
        local.rename(dest)
    finally:
        if local.exists():shutil.rmtree(local)


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("role",choices=("admit","worker","collect"))
    parser.add_argument("--agent")
    parser.add_argument("--arm")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--experiment",choices=("R6C","R7","R8"),default="R6C")
    args=parser.parse_args()
    if not (g1.ROOT/"result.json").is_file() or not (s.ROOT/"result.json").is_file():
        result=None
    else:
        parent=lane.published(g1.ROOT/"result.json"); frozen=lane.published(s.ROOT/"result.json")
        if args.experiment=="R8":
            from tools import conductor_survive_r8_admit as r8_runner
            result=r8_runner.run_committed(parent,frozen,role=args.role,agent=args.agent,arm=args.arm)
        elif args.experiment=="R7":
            from tools import conductor_survive_r7_admit as r7_runner
            result=r7_runner.run_committed(parent,frozen,role=args.role,agent=args.agent,arm=args.arm)
        else:
            result=run(parent,frozen,role=args.role,agent=args.agent,arm=args.arm)
            if args.role=="admit" and result is None:
                from tools import conductor_survive_r7_admit as r7_runner
                result=r7_runner.run_committed(parent,frozen,role="admit")
            if args.role=="admit" and result is None:
                from tools import conductor_survive_r8_admit as r8_runner
                result=r8_runner.run_committed(parent,frozen,role="admit")
        if isinstance(result,dict):result.setdefault("experiment",args.experiment)
    if args.role=="admit":
        need(args.out is not None,"R6C_OUTPUT")
        args.out.write_text(json.dumps(result or {"include":[],"collect":False}))
    if (args.role in ("worker","collect") and result=="HOLD_NO_EXACT_RUNTIME"
            or args.role=="collect" and result=="HOLD_MISSING_WORKERS"):
        # Signal a checked hold only to the explicit KEY recovery path.
        # Errors and missing receipts without these exact causes still fail.
        if os.environ.get("R6C_KEY_RECOVERY")=="1" and os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"],"a") as out:
                print("runtime_hold=true",file=out)
            print("::warning::SURVIVE R6C "+result+"; no completed result credited")
            return
    if args.role=="worker":
        # Failure/HOLD cannot masquerade as completed worker.
        need(args.agent in ("SCOUT_DEMIHEAD_08","SCOUT_INAIHR_03") and args.arm in ARMS,"R6C_WORKER_ID")
        frozen=lane.published(s.ROOT/"result.json")
        b=lane.published(lane.STATE/"SURVIVE_FIXED_META_CONTROL_R6B"/frozen["sha256"]/"result.json")
        if args.experiment=="R8":
            from tools import conductor_survive_r8_admit as r8_runner
            src=r8_runner.source_context(parent,frozen)
            need(src is not None,"R8_WORKER_SOURCE")
            target=src[6]/"workers"/(args.agent+"-"+args.arm)
        elif args.experiment=="R7":
            from tools import conductor_survive_r7_admit as r7_runner
            previous=lane.published(ROOT/frozen["sha256"]/b["sha256"]/"plan.json")
            target=r7_runner.ROOT/frozen["sha256"]/previous["sha256"]/"workers"/(args.agent+"-"+args.arm)
        else:target=ROOT/frozen["sha256"]/b["sha256"]/"workers"/(args.agent+"-"+args.arm)
        need((target/"receipt.json").is_file(),"R6C_WORKER_NO_RECEIPT")


if __name__=="__main__":
    main()
