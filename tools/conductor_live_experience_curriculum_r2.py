"""Paired order-only successor of the unmerged success-attractor R1 (#1228).

The protected control and the research arm see the exact same multiset of
real observations and own batches. No generation, resampling or promotion.
"""
from collections import Counter
from tools.beacon_external_receiver import sha

PARENT_SHA = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
METHOD_ID = "SUCCESS_ATTRACTOR_ORDER_ONLY_R2"
METHOD = {
    "OWN": "unchanged own-corpus control",
    "EXPERIENCE": "unchanged ordinary live order; primary matched control",
    "REPLAY_BALANCED": "same live examples and ordinals; success then nearest remaining failure",
    "same_parent": True, "same_cohort": True, "same_optimizer": True,
    "same_total_steps": 24, "same_live_example_multiset": True,
    "same_own_batch_ordinals": True, "method_id": METHOD_ID,
    "method_claim": "PROSPECTIVE_EXAM_REQUIRED",
    "primary_endpoint": "balanced_accuracy_REPLAY_BALANCED_minus_EXPERIENCE",
    "confirmation": "strictly positive balanced accuracy; neither class recall decreases; exact paired source-run sign-flip test p<=0.05; protected gate passes; independent MAAT required",
    "paired_test": "per-row class-weighted difference in correctness aggregated by source run; enumerate all sign flips of run contributions; one-sided tail including equality",
    "scope": "one bounded G66 research experiment, not hereditary optimizer continuation",
    "production_authority": False,
}

def shingles(ids):
    return set(zip(ids, ids[1:]))

def similarity(a, b):
    x, y = shingles(a), shingles(b)
    return len(x & y) / len(x | y) if x | y else 0.0

def paired_schedule(rows, legacy):
    """Retain every control sample occurrence, changing only its order."""
    features = {}
    for row in rows:
        k = sha(row["feature"])
        if k in features and features[k]["target"] != row["target"]:
            raise ValueError("CURRICULUM_AMBIGUOUS_SOURCE")
        features[k] = row
    control = legacy["EXPERIENCE"]
    if not control or len({a[0] for a in control}) != len(control):
        raise ValueError("CURRICULUM_CONTROL_ORDINALS")
    for _, k, c in control:
        if k not in features or features[k]["target"] != c or c not in ("success", "failure"):
            raise ValueError("CURRICULUM_SOURCE_BIND")
    success = [(k, c) for _, k, c in control if c == "success"]
    failure = [(k, c) for _, k, c in control if c == "failure"]
    if not success or not failure:
        raise ValueError("CURRICULUM_BOTH_CLASSES")
    # Start from coherent observed success regions, then pair the nearest
    # remaining real failure. Rank only by training features, never exam data.
    distinct = sorted(set(k for k, _ in success))
    centrality = {k: sum(similarity(features[k]["feature"], features[x]["feature"])
                         for x in distinct) for k in distinct}
    success.sort(key=lambda a: (-centrality[a[0]], a[0]))
    ordered = []
    while success:
        item = success.pop(0)
        ordered.append(item)
        if failure:
            j = min(range(len(failure)), key=lambda i: (
                -similarity(features[item[0]]["feature"], features[failure[i][0]]["feature"]),
                failure[i][0]))
            ordered.append(failure.pop(j))
    ordered.extend(sorted(failure))
    candidate = [[control[i][0], k, c] for i, (k, c) in enumerate(ordered)]
    if Counter((k, c) for _, k, c in candidate) != Counter((k, c) for _, k, c in control):
        raise ValueError("CURRICULUM_EXPOSURE_MISMATCH")
    return {"OWN": legacy["OWN"], "EXPERIENCE": control, "REPLAY_BALANCED": candidate}
