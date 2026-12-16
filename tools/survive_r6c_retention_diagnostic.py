"""Read-only R6C per-task retention diagnostic. Never selects training candidates.

Usage: python -m tools.survive_r6c_retention_diagnostic PATH_TO_COMPARISON_RESULT
Output: JSON on stdout. No checkpoint or optimizer writes.
"""
import argparse
import json
import math
from pathlib import Path


def diagnose(data, agent="SCOUT_DEMIHEAD_08"):
    assert data["schema"] == "janus.survive.r6c.fresh.result.v1"
    assert data["authority"] is False and data["production_promotion"] is False
    arms = data["agents"][agent]
    report = {"schema": "janus.survive.r6c.retention.diagnostic.v1",
              "authority": False, "production_promotion": False,
              "independent_exam": False, "agent": agent, "arms": {}}
    for name in ("FIXED", "ADAPTIVE", "PARETO"):
        row = arms[name]
        retention = row["retention"]
        assert retention["scope"] == "PREVIOUS_G1_HELD_RETENTION_ONLY__NOT_FRESH_EXAM"
        risk = retention["risk"]
        assert math.isclose(risk, 0.0005, rel_tol=0, abs_tol=1e-12)
        failures = []
        for item in retention["rows"]:
            assert math.isfinite(item["candidate_nll"]) and math.isfinite(item["parent_nll"])
            limit = item["parent_nll"] * (1 + risk)
            assert math.isclose(limit, item["limit"], rel_tol=0, abs_tol=1e-9)
            if item["candidate_nll"] > limit:
                failures.append({"task": item["task"], "root": item["root"],
                                 "target": item["target"], "parent_nll": item["parent_nll"],
                                 "candidate_nll": item["candidate_nll"],
                                 "limit": limit, "excess_nll": item["candidate_nll"] - limit})
        assert len(failures) == retention["regressed_groups"]
        acquisition = row["task_acquisition"]
        report["arms"][name] = {
            "accepted_steps": row["accepted"], "protected_no_harm": row["protected_no_harm"],
            "local_dual_pass": row["local_dual_pass"],
            "regressed_previous_tasks": failures,
            "new_correct": acquisition["new_correct"],
            "lost_previous": acquisition["lost_previous"],
            "functional_gain_local": acquisition["functional_gain_local"]}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comparison_result", type=Path)
    parser.add_argument("--agent", default="SCOUT_DEMIHEAD_08")
    args = parser.parse_args()
    result = diagnose(json.loads(args.comparison_result.read_text()), args.agent)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
