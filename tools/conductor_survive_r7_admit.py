"""R7 source-only admission. Publish no weights and never repeat R6C."""
import os
from pathlib import Path
from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from tools import conductor_hereditary_successor_r1 as g2
from tools import conductor_survive_r6c_r1 as r6c
from tools import survive_fresh_paired_r7 as r7

ROOT = lane.STATE / "SURVIVE_FRESH_PAIRED_R7"

def main():
    r6c.need(os.getenv("GITHUB_ACTIONS") == "true"
             and os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
             and os.getenv("GITHUB_REF") == "refs/heads/main"
             and os.getenv("GITHUB_JOB") == "admit"
             and os.getenv("GITHUB_RUN_ATTEMPT") == "1", "R7_SCOPE")
    from tools import conductor_live_experience_train_r1 as intake
    parent = lane.published(g1.ROOT / "result.json")
    frozen = lane.published(g2.ROOT / "result.json")
    history = r6c.historical_inputs(parent, frozen)
    if history is None:
        print("R7 HOLD_HEREDITARY_CUSTODY")
        return
    p, q, r5, r5root, adaptive, fixed, fixed_path = history
    previous = lane.published(r6c.ROOT / frozen["sha256"] /
                              fixed["sha256"] / "plan.json")
    r6c.need(previous["source_g2"] == frozen["sha256"], "R7_PARENT")
    historical = [*p["train"], *p["held"], *q["train"], *q["held"],
                  *previous["fit"], *previous["validation"], *previous["held"]]
    _, cutoff = r6c.cutoff_for(fixed_path, intake)
    from datetime import datetime, timezone
    latest = max(intake.utc(r["run_metadata"]["created_at"])
                 for r in []) if False else cutoff
    # Every R7 sample must be newer than the historical R6C cohort.
    stamps = r6c.validate_sources(previous["fit"] + previous["validation"] +
                                   previous["held"], cutoff,
                                   p.get("feature_encoding", g1.VERBOSE_ENCODING),
                                   q["inherited_context"], intake)
    latest = max(stamps)
    plan = r7.plan_fresh(q["inherited_context"], intake, historical,
                         latest, p.get("feature_encoding", g1.VERBOSE_ENCODING))
    if plan is None:
        print("R7 HOLD_FRESH_MATCHED_COHORT")
        return
    plan.update({"source_g2": frozen["sha256"],
                 "source_r6c": previous["sha256"],
                 "parent_manifest": {a: q["parents"][a]["manifest"] for a in q["agents"]},
                 "agents": q["agents"], "run": os.environ["GITHUB_RUN_ID"]})
    dest = ROOT / frozen["sha256"] / previous["sha256"] / "plan.json"
    if dest.exists():
        old = lane.published(dest)
        r6c.need(old["source_r6c"] == previous["sha256"], "R7_EXISTING_PLAN")
        print("R7 EXISTING_PLAN_NO_REPEAT", old["sha256"])
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = g1.save_json(dest, plan)
    print("R7 FRESH_PLAN_CANDIDATE", dest, result["sha256"])
    print("R7 NO_TRAINING_NO_PROMOTION")

if __name__ == "__main__":
    main()
