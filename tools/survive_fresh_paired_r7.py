"""SURVIVE R7: fresh-only paired-cycle admission, research scope.

This source-bound planner refuses reuse of any historical R6C row. It is
deliberately independent of existing immutable R6C experiment directories.
It does not train, promote, or score MAAT held data.
"""
from tools import conductor_hereditary_civilization_r1 as g1
from tools import conductor_survive_r6c_r1 as r6c
from tools import conductor_closed_learning as lane

ARMS = ("FIXED", "ADAPTIVE")
METHOD = "FIT_ONLY_PAIRED_SMOOTH_WORST_CLASS_NLL_V1"


def paired_schedule(fit):
    """Six distinct fit-only pairs: equal class participation, no held targets."""
    by_class = {label: [r for r in fit if r["target"] == label] for label in g1.LABELS}
    r6c.need(len(fit) == 6 and all(len(v) == 3 for v in by_class.values())
             and len({r["root"] for r in fit}) == 6, "R7_PAIR_BALANCE")
    positions = {r["root"]: i for rows in by_class.values() for i, r in enumerate(rows)}
    pairs = []
    for row in fit:
        other = next(label for label in g1.LABELS if label != row["target"])
        shift = int(row["target"] == "failure")
        pairs.append([row, by_class[other][(positions[row["root"]] + shift) % 3]])
    r6c.need(len({frozenset(x["root"] for x in pair) for pair in pairs}) == 6,
             "R7_PAIR_DUPLICATION")
    return pairs

def plan_fresh(context, intake, historical_rows, cutoff, encoding, *, canonical_only=False,
               historical_feature_aliases=()):
    """Return a new balanced time-separated cohort or HOLD.

    intake is the existing real-experience trainer module; no synthetic rows.
    """
    seen_roots = {r["root"] for r in historical_rows}
    seen_features = {r["feature_sha256"] for r in historical_rows} | set(historical_feature_aliases)
    seen_heads = {(r["identity"]["repository"], r["identity"]["head"])
                  for r in historical_rows}
    data = g1.source_rows(context, intake, excluded=seen_roots,
                          excluded_features=seen_features, after=cutoff,
                          encoding=encoding, excluded_heads=seen_heads,
                          canonical_only=canonical_only)
    if data is None:
        return None
    queue, train, held = data
    validation = [next(r for r in train if r["target"] == label)
                  for label in g1.LABELS]
    fit = [r for r in train if r not in validation]
    r6c.need(len(historical_rows) >= 12, "R7_HISTORICAL_CUSTODY")
    r6c.validate_partitions(historical_rows[:8], historical_rows[8:12],
                            historical_rows[12:], fit, validation, held)
    stamps = r6c.validate_sources(fit + validation + held,
                                   cutoff, encoding, context, intake)
    r6c.need(max(stamps[:8]) < min(stamps[8:]), "R7_TIME_SPLIT")
    # Keep the future held set sealed until both arms' archives are frozen.
    return {"schema": "janus.survive.r7.fresh.paired.plan.v1",
            "queue": queue, "fit": fit, "validation": validation,
            "held": held, "arms": list(ARMS),
            "risk": r6c.RISK, "source_cutoff": cutoff.isoformat(),
            "method": METHOD, "paired_fit_roots": [[r["root"] for r in pair] for pair in paired_schedule(fit)],
            "authority": False, "production_promotion": False,
            "independent_exam": False}

def paired_admission(plan, fixed, adaptive):
    """Compare immutable source-bound results; no champion promotion."""
    r6c.need(plan["arms"] == list(ARMS) and
             plan["authority"] is False and
             plan["production_promotion"] is False, "R7_PLAN")
    r6c.need(fixed["plan"] == adaptive["plan"] and
             fixed["plan"] == lane.digest(plan), "R7_MATCHED_PLAN")
    r6c.need(fixed["parent"] == adaptive["parent"] and
             fixed["held_ids"] == adaptive["held_ids"], "R7_MATCHED_HELD")
    r6c.need(fixed["sealed_before_held"] is True and
             adaptive["sealed_before_held"] is True, "R7_SEALED")
    for result in (fixed, adaptive):
        r6c.need(result["authority"] is False and
                 result["independent_exam"] is False, "R7_NO_PROMOTION")
    return {"fixed": fixed["held_nll"],
            "adaptive": adaptive["held_nll"],
            "adaptive_gain": fixed["held_nll"] - adaptive["held_nll"],
            "authority": False, "production_promotion": False,
            "independent_exam": False}
