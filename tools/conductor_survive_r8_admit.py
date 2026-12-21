"""R8: admit a *new* real-experience cohort after completed R7, without replay.

Research-only source planner. The existing R7 comparison is immutable; this
module cannot grant training authority or change G66/MAAT.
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

def main():
    r7runner.scope("admit")
    parent = lane.published(g1.ROOT / "result.json")
    frozen = lane.published(g2.ROOT / "result.json")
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
    path = dest / "plan.json"
    if path.is_file():
        existing = lane.published(path)
        r6c.need(existing["source_r7_result"] == result7["sha256"]
                 and existing["source_cutoff"] == latest.isoformat()
                 and existing["authority"] is False
                 and existing["independent_exam"] is False, "R8_EXISTING_CUSTODY")
        print("R8 EXISTING_FRESH_PLAN", existing["sha256"], flush=True)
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
    prior_features = {r["feature_sha256"] for r in prior_rows}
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
                              latest, encoding, canonical_only=True)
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
    candidate.update(schema="janus.survive.r8.fresh.paired.plan.v1",
                     source_scope="CANONICAL_FIRST_ATTEMPT__ALL_PUBLISHED_CONFLICT_QUARANTINE",
                     source_g2=frozen["sha256"], source_r7_plan=plan7["sha256"],
                     source_r7_result=result7["sha256"], source_r7_publication=pub,
                     source_cutoff=latest.isoformat(),
                     agents=q["agents"], parent_manifest={
                         a: q["parents"][a]["manifest"] for a in q["agents"]},
                     run=os.environ["GITHUB_RUN_ID"],
                     authority=False, production_promotion=False, independent_exam=False)
    dest.mkdir(parents=True, exist_ok=True)
    saved = g1.save_json(path, candidate)
    print("R8 NEW_REAL_COHORT_PLAN", path, saved["sha256"], flush=True)
    print("R8 RESEARCH_PLAN_ONLY_NO_WEIGHTS_CHANGED", flush=True)

if __name__ == "__main__":
    main()
