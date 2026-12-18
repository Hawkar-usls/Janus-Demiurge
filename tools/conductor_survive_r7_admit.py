"""R7: fresh source admission and dispatch through the existing SURVIVE mesh."""
import os
from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from tools import conductor_hereditary_successor_r1 as g2
from tools import conductor_survive_r6c_r1 as r6c
from tools import survive_fresh_paired_r7 as r7

ROOT = lane.STATE / "SURVIVE_FRESH_PAIRED_R7"

def scope(role):
    r6c.need(os.getenv("GITHUB_ACTIONS") == "true"
             and os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
             and os.getenv("GITHUB_REF") == "refs/heads/main"
             and os.getenv("GITHUB_JOB") == role
             and os.getenv("GITHUB_RUN_ATTEMPT") == "1", "R7_SCOPE")

def original(parent, frozen):
    from tools import conductor_live_experience_train_r1 as intake
    history = r6c.historical_inputs(parent, frozen)
    if history is None:
        print("R7 HOLD_HEREDITARY_CUSTODY", flush=True)
        return None
    p, q, r5, r5root, adaptive, fixed, fixed_path = history
    old_dir = r6c.ROOT / frozen["sha256"] / fixed["sha256"]
    if not (old_dir / "comparison/result.json").is_file():
        print("R7 HOLD_R6C_COMPARISON", flush=True)
        return None
    previous = lane.published(old_dir / "plan.json")
    comparison = lane.published(old_dir / "comparison/result.json")
    r6c.need(previous["source_g2"] == frozen["sha256"]
             and comparison["schema"] == "janus.survive.r6c.fresh.result.v1"
             and comparison["plan"] == previous["sha256"]
             and comparison["source_g2"] == frozen["sha256"]
             and comparison["authority"] is False and comparison["independent_exam"] is False,
             "R7_PARENT")
    historical = [*p["train"], *p["held"], *q["train"], *q["held"],
                  *previous["fit"], *previous["validation"], *previous["held"]]
    _, cutoff = r6c.cutoff_for(fixed_path, intake)
    encoding = p.get("feature_encoding", g1.VERBOSE_ENCODING)
    stamps = r6c.validate_sources(previous["fit"] + previous["validation"] +
                                   previous["held"], cutoff, encoding,
                                   q["inherited_context"], intake)
    publication, published_at = r6c.cutoff_for(old_dir / "comparison/result.json", intake)
    latest = max(max(stamps), published_at)
    dest = ROOT / frozen["sha256"] / previous["sha256"]
    return history, previous, comparison, historical, latest, publication, dest, intake

def binding(parent, frozen, src):
    history, previous, comparison, historical, cutoff, publication, dest, intake = src
    p, q, r5, r5root, adaptive, fixed, fixed_path = history
    return {"source_g2": frozen["sha256"], "source_r6c": previous["sha256"],
            "source_r6c_result": comparison["sha256"], "source_r6c_publication": publication,
            "source_g1": parent["sha256"], "source_r5": r5["sha256"],
            "parent_manifest": {a: q["parents"][a]["manifest"] for a in q["agents"]},
            "agents": q["agents"], "method": r7.METHOD,
            "steps": r6c.STEPS, "lr": g1.LR, "risk": r6c.RISK,
            "source_cutoff": cutoff.isoformat()}

def main():
    scope("admit")
    parent = lane.published(g1.ROOT / "result.json")
    frozen = lane.published(g2.ROOT / "result.json")
    src = original(parent, frozen)
    if src is None:return
    history, previous, comparison, historical, latest, publication, dest, intake = src
    p, q, *_ = history
    path = dest / "plan.json"
    if path.is_file():
        existing = lane.published(path)
        r6c.need(all(existing[k] == v for k,v in binding(parent,frozen,src).items()), "R7_EXISTING_PLAN")
        result_path = dest / "comparison" / "result.json"
        if result_path.is_file():
            result = lane.published(result_path)
            r6c.need(result["plan"] == existing["sha256"]
                     and result["authority"] is False
                     and result["independent_exam"] is False,
                     "R7_EXISTING_RESULT_BIND")
            for agent, arms in sorted(result["agents"].items()):
                for arm, row in sorted(arms.items()):
                    acquisition = row["task_acquisition"]
                    print("R7_MEASURED_AGENT", agent, arm,
                          "accepted="+str(row["accepted"]),
                          "new_correct="+str(acquisition["new_correct"]),
                          "success_correct="+str(acquisition["classes"]["success"]["candidate_correct"]),
                          "functional_gain_local="+str(acquisition["functional_gain_local"]).lower(),
                          flush=True)
            print("R7 COMPLETED_RESEARCH_NO_NEW_CYCLE", result["sha256"], flush=True)
        else:
            print("R7 EXISTING_PLAN_PENDING_MESH", existing["sha256"], flush=True)
        return
    print("R7 FRESH_CUTOFF", latest.isoformat(), "HISTORICAL_ROWS", len(historical), flush=True)
    plan = r7.plan_fresh(q["inherited_context"], intake, historical,
                         latest, p.get("feature_encoding", g1.VERBOSE_ENCODING))
    if plan is None:
        # Explicitly distinguish a legitimate fresh-source HOLD from a failed
        # training worker. No old cohort is reused and no admission is forged.
        print("R7 HOLD_FRESH_MATCHED_COHORT",
              "source_cutoff="+latest.isoformat(),
              "historical_rows="+str(len(historical)),
              "source_g2="+frozen["sha256"],
              "training_executed=false",
              "awaiting=NEW_BALANCED_DISJOINT_REAL_EXPERIENCE", flush=True)
        return
    plan.update(binding(parent,frozen,src))
    plan["run"] = os.environ["GITHUB_RUN_ID"]
    dest.mkdir(parents=True, exist_ok=True)
    result = g1.save_json(path, plan)
    print("R7 FRESH_PLAN_CANDIDATE", path, result["sha256"], flush=True)
    print("R7 NO_TRAINING_NO_PROMOTION", flush=True)

def run_committed(parent,frozen,*,role,agent=None,arm=None):
    scope(role)
    src = original(parent,frozen)
    if src is None:return None
    history, previous, comparison, historical, cutoff, publication, dest, intake = src
    p,q,r5,r5root,*_ = history
    path=dest/"plan.json"
    if not path.is_file():
        print("R7 HOLD_COMMITTED_FRESH_PLAN",flush=True)
        return None
    plan=lane.published(path)
    r6c.need(plan["schema"]=="janus.survive.r7.fresh.paired.plan.v1"
             and all(plan[k]==v for k,v in binding(parent,frozen,src).items())
             and plan["arms"]==list(r7.ARMS)
             and plan["authority"] is False and plan["production_promotion"] is False
             and plan["independent_exam"] is False and plan["run"]!=os.environ["GITHUB_RUN_ID"],
             "R7_COMMITTED_PLAN_BIND")
    result_path=dest/"comparison/result.json"
    if result_path.is_file():
        result=lane.published(result_path)
        r6c.need(result["schema"]=="janus.survive.r7.fresh.result.v1"
                 and result["plan"]==plan["sha256"] and result["authority"] is False,
                 "R7_NO_REPEAT_BIND")
        print("R7 EXISTING_NO_REPEAT",result["sha256"],flush=True)
        return None
    r6c.need(not result_path.parent.exists(),"R7_PARTIAL_COMPARISON")
    fit,validation,held=(plan[k] for k in ("fit","validation","held"))
    r6c.validate_partitions(p["train"],p["held"],historical[12:],fit,validation,held)
    times=r6c.validate_sources(fit+validation+held,cutoff,p.get("feature_encoding",g1.VERBOSE_ENCODING),
                              q["inherited_context"],intake)
    r6c.need(max(times[:8])<min(times[8:]),"R7_TIME_SPLIT")
    pairs=r7.paired_schedule(fit)
    r6c.need(plan["paired_fit_roots"]==[[r["root"] for r in pair] for pair in pairs],"R7_PAIR_PLAN")
    jobs=r6c.task_matrix(plan["agents"],r7.ARMS)
    def done(x):
        return (dest/"workers"/(x["agent"]+"-"+x["arm"])/"receipt.json").is_file()
    missing=[job for job in jobs if not done(job)]
    if role=="admit":
        return {"include":missing,"collect":True,"directory":dest.as_posix(),
                "plan":plan["sha256"],"experiment":"R7"}
    if role=="worker":
        job={"agent":agent,"arm":arm}
        r6c.need(job in jobs,"R7_WORKER")
        if done(job):
            print("R7 WORKER_ALREADY_COMPLETE",agent,arm,flush=True)
            return None
        return r6c.execute(parent,frozen,p,q,r5,r5root,plan,result_path.parent,intake,
                           task=(agent,arm),experiment="R7")
    r6c.need(role=="collect","R7_ROLE")
    if missing:
        print("R7 HOLD_MISSING_WORKERS",missing,flush=True)
        return "HOLD_MISSING_WORKERS"
    return r6c.execute(parent,frozen,p,q,r5,r5root,plan,result_path.parent,intake,
                       collect=True,experiment="R7")

if __name__ == "__main__":
    main()
