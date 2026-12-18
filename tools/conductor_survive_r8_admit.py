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
    candidate = r7.plan_fresh(q["inherited_context"], intake, prior_rows,
                              latest, encoding)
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
