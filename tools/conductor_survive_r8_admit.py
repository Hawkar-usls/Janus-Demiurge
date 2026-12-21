"""R8: admit a *new* real-experience cohort after completed R7, without replay.

Research-only source planner and existing mesh consumer. The R7 comparison
is immutable. Fresh R8 inputs use lossless compact encoding; original memory
and held inputs retain their exact bytes. No G66/MAAT authority.
"""
import os
from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from tools import conductor_hereditary_successor_r1 as g2
from tools import conductor_survive_r6c_r1 as r6c
from tools import conductor_survive_r7_admit as r7runner
from tools import survive_fresh_paired_r7 as r7
from tools.arcus_elastic_context import plan_context, BOOTSTRAP_CAP

ROOT = lane.STATE / "SURVIVE_FRESH_PAIRED_R8"

def source_context(parent, frozen):
    lane.verify(parent)
    lane.verify(frozen)
    source = r7runner.original(parent, frozen)
    if source is None:
        return
    history, old_plan, old_result, historical, cutoff, publication, r7dir, intake = source
    plan_path = r7dir / "plan.json"
    result_path = r7dir / "comparison" / "result.json"
    if not (plan_path.is_file() and result_path.is_file()):
        print("R8 HOLD_R7_INCOMPLETE", flush=True)
        return
    plan7 = lane.published(plan_path)
    result7 = lane.published(result_path)
    lane.verify(plan7)
    lane.verify(result7)
    r6c.cutoff_for(plan_path, intake)
    r6c.need(result7["schema"] == "janus.survive.r7.fresh.result.v1"
             and result7["plan"] == plan7["sha256"]
             and result7["authority"] is False
             and result7["independent_exam"] is False
             and plan7["source_g2"] == frozen["sha256"], "R8_PARENT_CUSTODY")
    p, q, *_ = history
    encoding = p.get("feature_encoding", g1.VERBOSE_ENCODING)
    prior_rows = [*historical, *plan7["fit"], *plan7["validation"], *plan7["held"]]
    stamps = r6c.validate_sources(plan7["fit"] + plan7["validation"] + plan7["held"],
                                   cutoff, encoding, q["inherited_context"], intake)
    pub, published_at = r6c.cutoff_for(result_path, intake)
    latest = max(max(stamps), published_at)
    dest = ROOT / frozen["sha256"] / result7["sha256"]
    return history, plan7, result7, prior_rows, latest, pub, dest, intake


def historical_compact_aliases(rows, intake):
    """Bind the same original task across verbose and compact representations.

    No new cohort can recycle a previously spent example by changing its
    encoding. Reconstruct from its immutable source receipt, never its label
    or a truncated string. Old memory/held feature bytes remain unchanged.
    """
    from tools.conductor_live_experience_intake_r1 import validate_candidate
    aliases=set()
    for row in rows:
        obj=lane.published(lane.STATE/"LIVE_EXPERIENCE_INTAKE_R1"/"candidates"/(row["root"]+".json"))
        validate_candidate(obj,row["root"])
        matches=[task for task in obj["tasks"] if task["task_id"]==row["task"]]
        r6c.need(len(matches)==1 and obj["sha256"]==row["receipt"]
                 and obj["identity"]==row["identity"]
                 and matches[0]["observed_target"]==row["target"],"R8_ALIAS_SOURCE_BIND")
        task=matches[0]["input"]
        compact,verbose=g1.encode_feature(obj["identity"]["workflow"],task["job"],task["step"],
                                          intake,g1.COMPACT_ENCODING)
        r6c.need(compact is not None and row["feature"] in (compact,verbose)
                 and lane.digest(row["feature"])==row["feature_sha256"],"R8_ALIAS_FEATURE_BIND")
        aliases.add(lane.digest(compact))
        aliases.add(lane.digest(verbose))
    return aliases


def binding(frozen, src):
    history, plan7, result7, _, latest, pub, _, _ = src
    p, q, *_ = history
    return {"schema": "janus.survive.r8.fresh.paired.plan.v1",
            "source_scope": "CANONICAL_FIRST_ATTEMPT__ALL_PUBLISHED_CONFLICT_QUARANTINE",
            "source_g2": frozen["sha256"], "source_r7_plan": plan7["sha256"],
            "source_r7_result": result7["sha256"], "source_r7_publication": pub,
            "source_cutoff": latest.isoformat(), "agents": q["agents"],
            "parent_manifest": {a: q["parents"][a]["manifest"] for a in q["agents"]},
            "method": r7.METHOD, "arms": list(r7.ARMS), "risk": r6c.RISK,
            "feature_encoding": g1.COMPACT_ENCODING,
            "historical_feature_encoding": p.get("feature_encoding",g1.VERBOSE_ENCODING),
            "authority": False, "production_promotion": False, "independent_exam": False}


def committed_plan(frozen, src):
    history, _, _, prior_rows, cutoff, _, dest, intake = src
    p, q, *_ = history
    path = dest / "plan.json"
    if not path.is_file():
        return None
    plan = lane.published(path)
    lane.verify(plan)
    r6c.cutoff_for(path, intake)
    r6c.need(all(plan[k] == v for k,v in binding(frozen,src).items()), "R8_COMMITTED_PLAN_BIND")
    fit, validation, held = (plan[k] for k in ("fit", "validation", "held"))
    r6c.validate_partitions(p["train"], p["held"], prior_rows[12:], fit, validation, held)
    encoding = plan["feature_encoding"]
    aliases=historical_compact_aliases(prior_rows,intake)
    r6c.need(not aliases.intersection(row["feature_sha256"] for row in fit+validation+held),
             "R8_CROSS_ENCODING_OVERLAP")
    times = r6c.validate_sources(fit+validation+held, cutoff, encoding, q["inherited_context"], intake)
    r6c.need(max(times[:8]) < min(times[8:]), "R8_TIME_SPLIT")
    from tools.conductor_live_experience_intake_r1 import DIRECT_REPO
    r6c.need(all(row["identity"]["repository"] == DIRECT_REPO
                 and type(row["identity"]["attempt"]) is int and row["identity"]["attempt"] == 1
                 for row in fit+validation+held), "R8_CANONICAL_FIRST_ATTEMPT")
    r6c.need(plan["paired_fit_roots"] == [[r["root"] for r in pair] for pair in r7.paired_schedule(fit)],
             "R8_PAIR_PLAN")
    return plan


def completed_result(frozen, src, plan):
    _, _, _, _, _, _, dest, intake = src
    path = dest / "comparison" / "result.json"
    if not path.is_file():
        return None
    result = lane.published(path)
    lane.verify(result)
    r6c.cutoff_for(path, intake)
    r6c.need(result["schema"] == "janus.survive.r8.fresh.result.v1"
             and result["plan"] == plan["sha256"] and result["source_g2"] == frozen["sha256"]
             and result["authority"] is False and result["production_promotion"] is False
             and result["independent_exam"] is False and result["gs_delta"] == 0, "R8_RESULT_BIND")
    jobs = r6c.task_matrix(plan["agents"], r7.ARMS)
    r6c.need(set(result["agents"]) == set(plan["agents"])
             and all(set(arms) == set(r7.ARMS) for arms in result["agents"].values()), "R8_RESULT_ARMS")
    receipts = {(row["agent"],row["arm"]):row for row in result["worker_receipts"]}
    r6c.need(len(receipts) == len(result["worker_receipts"]) == len(jobs), "R8_WORKER_COUNT")
    for job in jobs:
        a, arm = job["agent"], job["arm"]
        path = dest/"workers"/(a+"-"+arm)/"receipt.json"
        obj = lane.published(path)
        lane.verify(obj)
        r6c.cutoff_for(path, intake)
        r6c.need(obj["schema"] == "janus.survive.r8.worker.v1" and obj["plan"] == plan["sha256"]
                 and obj["source_g2"] == frozen["sha256"] and obj["agent"] == a and obj["arm"] == arm
                 and obj["authority"] is False and obj["production_promotion"] is False
                 and obj["independent_exam"] is False and obj["sha256"] == receipts[a,arm]["receipt"]
                 and all(result["agents"][a][arm][k] == v for k,v in obj["result"].items()), "R8_WORKER_BIND")
    r6c.need(result["matched_effects"] == r6c.matched_effects(result["agents"],r7.ARMS), "R8_EFFECT_BIND")
    return result


def run_committed(parent,frozen,*,role,agent=None,arm=None):
    r7runner.scope(role)
    src = source_context(parent,frozen)
    if src is None:
        return None
    history, _, _, _, _, _, dest, intake = src
    p,q,r5,r5root,*_ = history
    plan = committed_plan(frozen,src)
    if plan is None:
        print("R8 HOLD_COMMITTED_FRESH_PLAN",flush=True)
        return None
    r6c.need(plan["run"] != os.environ["GITHUB_RUN_ID"], "R8_SAME_RUN_PLAN")
    if completed_result(frozen,src,plan) is not None:
        print("R8 EXISTING_NO_REPEAT",flush=True)
        return None
    result_dir = dest/"comparison"
    r6c.need(not result_dir.exists(), "R8_PARTIAL_COMPARISON")
    jobs = r6c.task_matrix(plan["agents"],r7.ARMS)
    def done(job):
        return (dest/"workers"/(job["agent"]+"-"+job["arm"])/"receipt.json").is_file()
    missing = [job for job in jobs if not done(job)]
    if role == "admit":
        return {"include":missing,"collect":True,"directory":dest.as_posix(),
                "plan":plan["sha256"],"experiment":"R8"}
    if role == "worker":
        job = {"agent":agent,"arm":arm}
        r6c.need(job in jobs,"R8_WORKER")
        if done(job):
            return None
        return r6c.execute(parent,frozen,p,q,r5,r5root,plan,result_dir,intake,task=(agent,arm),experiment="R8")
    r6c.need(role == "collect", "R8_ROLE")
    if missing:
        return "HOLD_MISSING_WORKERS"
    return r6c.execute(parent,frozen,p,q,r5,r5root,plan,result_dir,intake,collect=True,experiment="R8")


def main():
    r7runner.scope("admit")
    parent = lane.published(g1.ROOT / "result.json")
    frozen = lane.published(g2.ROOT / "result.json")
    src = source_context(parent,frozen)
    if src is None:
        return
    history, plan7, result7, prior_rows, latest, pub, dest, intake = src
    p, q, *_ = history
    encoding = g1.COMPACT_ENCODING
    path = dest / "plan.json"
    if path.is_file():
        existing = committed_plan(frozen,src)
        result = completed_result(frozen,src,existing)
        print("R8 EXISTING_FRESH_PLAN", existing["sha256"],
              "COMPARISON_COMPLETE" if result is not None else "PENDING_MESH", flush=True)
        return
    # Source-only witness for newly collected receipts. This does not admit a
    # candidate, inspect held outcomes, or change the frozen R7/R8 gates.
    from tools.conductor_live_experience_intake_r1 import validate_candidate
    queue_path = lane.STATE / "LIVE_EXPERIENCE_INTAKE_R1" / "latest.json"
    queue = lane.published(queue_path)
    intake.check(queue)
    prior_roots = {r["root"] for r in prior_rows}
    prior_heads = {(r["identity"]["repository"], r["identity"]["head"])
                   for r in prior_rows}
    prior_features = {r["feature_sha256"] for r in prior_rows} | historical_compact_aliases(prior_rows,intake)
    by_root = {r["root"]: r for r in queue["roots"]}
    witness = []
    for root in queue.get("new_roots", []):
        ref = by_root.get(root)
        if ref is None:
            witness.append({"root": root, "reason": "NOT_IN_ACTIVE_WINDOW"})
            continue
        obj = lane.published(queue_path.parent / "candidates" / (root + ".json"))
        validate_candidate(obj, root)
        r6c.need(obj["sha256"] == ref["receipt_sha256"], "R8_WITNESS_RECEIPT_BIND")
        ident = obj["identity"]
        created = intake.utc(obj["run_metadata"]["created_at"])
        label = obj["run_metadata"]["conclusion"]
        reasons = []
        from tools.conductor_live_experience_intake_r1 import DIRECT_REPO
        if ident["repository"]!=DIRECT_REPO:
            reasons.append("NONCANONICAL_REPOSITORY")
        if type(ident["attempt"]) is not int or ident["attempt"]!=1:
            reasons.append("NOT_FIRST_ATTEMPT")
        if root in prior_roots:
            reasons.append("HISTORICAL_ROOT")
        if (ident["repository"], ident["head"]) in prior_heads:
            reasons.append("HISTORICAL_HEAD")
        if created <= latest:
            reasons.append("BEFORE_R7_PUBLICATION")
        if label not in g1.LABELS:
            reasons.append("UNSUPPORTED_OUTCOME")
        features = set()
        feature_audit = {"tasks": len(obj["tasks"]), "matching_outcome": 0,
                         "leak_or_scrub_rejected": 0, "over_context": 0,
                         "historical_feature": 0, "novel_feature": 0,
                         "over_context_details": []}
        if not reasons:
            for task in obj["tasks"]:
                if task["observed_target"] != label:
                    continue
                feature_audit["matching_outcome"] += 1
                ids, _ = g1.encode_feature(ident["workflow"], task["input"]["job"],
                                           task["input"]["step"], intake, encoding)
                if ids is None:
                    feature_audit["leak_or_scrub_rejected"] += 1
                    continue
                if len(ids) > q["inherited_context"]:
                    feature_audit["over_context"] += 1
                    # Measure a lossless representation using the existing
                    # encoder. Never truncate or admit a shortened feature.
                    compact, original = g1.encode_feature(
                        ident["workflow"], task["input"]["job"],
                        task["input"]["step"], intake, g1.COMPACT_ENCODING)
                    feature_audit["over_context_details"].append({
                        "task": task["task_id"], "selected_tokens": len(ids),
                        "compact_tokens": len(compact) if compact is not None else None,
                        "original_tokens": len(original) if original is not None else None,
                        "context": q["inherited_context"],
                        "compact_fits": compact is not None
                        and len(compact) <= q["inherited_context"],
                        # Shadow-only capacity probe. Actual model context,
                        # inherited weights and source admission stay frozen.
                        "adaptive_shadow": plan_context(
                            q["inherited_context"], [len(compact)],
                            attention_pairs=BOOTSTRAP_CAP ** 2,
                            checkpoint_limit=BOOTSTRAP_CAP)
                        if compact is not None else None,
                        "minimum_required_context": len(compact)
                        if compact is not None else None})
                    continue
                digest = lane.digest(ids)
                features.add(digest)
                feature_audit["historical_feature" if digest in prior_features
                              else "novel_feature"] += 1
            if not features - prior_features:
                reasons.append("NO_NEW_ELIGIBLE_FEATURE")
        witness.append({"root": root, "repository": ident["repository"],
                        "workflow": ident["workflow"], "head": ident["head"],
                        "created_at": created.isoformat(), "outcome": label,
                        "novel_features": len(features - prior_features),
                        "feature_audit": feature_audit,
                        "reasons": reasons or ["SOURCE_GATES_PASS_NOT_ADMITTED"]})
    import json
    print("R8_NEW_ROOT_WITNESS", json.dumps(witness, sort_keys=True), flush=True)
    candidate = r7.plan_fresh(q["inherited_context"], intake, prior_rows,
                              latest, encoding, canonical_only=True,
                              historical_feature_aliases=prior_features)
    if candidate is None:
        # Diagnose intake freshness from sealed source metadata only; never
        # treat a green CI or historical cohort as a new training receipt.
        feedback = lane.live_training_feedback()
        queue_path = lane.STATE / "LIVE_EXPERIENCE_INTAKE_R1" / "latest.json"
        if feedback is not None and queue_path.is_file():
            queue = lane.published(queue_path)
            r6c.need(queue["sha256"] == feedback["sha256"], "R8_QUEUE_FEEDBACK_BIND")
            print("R8_SOURCE_QUEUE", "roots="+str(len(queue["roots"])),
                  "feedback_bound=true", "cutoff="+latest.isoformat(), flush=True)
        else:
            print("R8_SOURCE_QUEUE feedback_or_queue_missing", flush=True)
        print("R8 HOLD_NEW_BALANCED_DISJOINT_REAL_EXPERIENCE",
              "cutoff="+latest.isoformat(),
              "excluded_rows="+str(len(prior_rows)),
              "training_executed=false", flush=True)
        return
    candidate.update(binding(frozen,src))
    candidate["run"] = os.environ["GITHUB_RUN_ID"]
    dest.mkdir(parents=True, exist_ok=True)
    saved = g1.save_json(path, candidate)
    print("R8 NEW_REAL_COHORT_PLAN", path, saved["sha256"], flush=True)
    print("R8 RESEARCH_PLAN_ONLY_NO_WEIGHTS_CHANGED", flush=True)

if __name__ == "__main__":
    main()
