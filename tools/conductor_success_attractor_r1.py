"""Success-attractor curriculum for real, source-bound JANUS experience.

The learner gets more examples from verified success regions, while retaining
near-boundary failures and novel successes. No generated samples, no exam data,
no outcome leakage into features, and no admission/promotion authority.
"""
from collections import defaultdict
from tools.beacon_external_receiver import sha

POLICY = {
    "schema": "janus.success_attractor.curriculum.r1",
    "success_attractor_fraction": 0.60,
    "boundary_contrast_fraction": 0.25,
    "novel_success_fraction": 0.15,
    "cluster_jaccard_threshold": 0.50,
    "max_same_root_per_role": 2,
    "source": "VERIFIED_REAL_LIVE_EXPERIENCE_ONLY",
    "synthetic_examples": False,
    "independent_exam": False,
    "training_admission": False,
    "production_promotion": False,
    "authority": False,
}


def _similarity(left, right):
    a, b = set(left), set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _pool(rows):
    grouped = defaultdict(lambda: {"roots": set(), "row": None, "labels": set()})
    for row in rows:
        feature = row.get("feature")
        target = row.get("target")
        root = row.get("root")
        if target not in ("success", "failure") or not isinstance(feature, list) or not feature:
            raise ValueError("SUCCESS_ATTRACTOR_ROW")
        if not isinstance(root, str) or not root:
            raise ValueError("SUCCESS_ATTRACTOR_ROOT")
        key = sha(feature)
        item = grouped[key]
        item["roots"].add(root)
        item["labels"].add(target)
        if item["row"] is None:
            item["row"] = row
    # A feature with contradictory real outcomes is not a success attractor
    # or a failure target. It remains in source memory for later diagnosis.
    return {
        key: {**value, "key": key}
        for key, value in grouped.items()
        if len(value["labels"]) == 1
    }


def _success_centres(pool):
    successes = [v for v in pool.values() if "success" in v["labels"]]
    successes.sort(key=lambda v: (-len(v["roots"]), -len(v["row"]["feature"]), v["key"]))
    centres = []
    for item in successes:
        best = None
        best_score = 0.0
        for centre in centres:
            score = _similarity(item["row"]["feature"], centre["row"]["feature"])
            if score > best_score:
                best, best_score = centre, score
        if best is not None and best_score >= POLICY["cluster_jaccard_threshold"]:
            best["members"].append(item)
            best["roots"].update(item["roots"])
        else:
            centres.append({"row": item["row"], "members": [item],
                            "roots": set(item["roots"]), "key": item["key"]})
    centres.sort(key=lambda c: (-len(c["roots"]), -len(c["members"]), c["key"]))
    return centres


def _ordered(pool, centres, target, role):
    candidates = [v for v in pool.values() if target in v["labels"]]
    if not candidates:
        return []
    if role == "attractor":
        centre_keys = {m["key"] for c in centres for m in c["members"]}
        candidates = [v for v in candidates if v["key"] in centre_keys]
        score = lambda v: (len(v["roots"]), len(v["row"]["feature"]))
        candidates.sort(key=lambda v: (-score(v)[0], -score(v)[1], v["key"]))
    elif role == "contrast":
        def distance(v):
            return max((_similarity(v["row"]["feature"], c["row"]["feature"])
                        for c in centres), default=0.0)
        candidates.sort(key=lambda v: (-distance(v), -len(v["roots"]), v["key"]))
    else:
        centre_members = {m["key"] for c in centres for m in c["members"]}
        candidates = [v for v in candidates if v["key"] not in centre_members] or candidates
        candidates.sort(key=lambda v: (len(v["roots"]), v["key"]))
    return candidates


def build_schedule(rows, live_ordinals):
    """Return [ordinal, feature_sha, label] entries for live update positions."""
    ordinals = list(live_ordinals)
    if any(type(x) is not int or x <= 0 for x in ordinals) or len(set(ordinals)) != len(ordinals):
        raise ValueError("SUCCESS_ATTRACTOR_ORDINALS")
    if not ordinals:
        return []
    pool = _pool(rows)
    centres = _success_centres(pool)
    if not centres:
        raise ValueError("SUCCESS_ATTRACTOR_NO_VERIFIED_SUCCESS_CENTRE")
    attractors = _ordered(pool, centres, "success", "attractor")
    contrasts = _ordered(pool, centres, "failure", "contrast")
    exploration = _ordered(pool, centres, "success", "explore")
    if not attractors or not contrasts:
        raise ValueError("SUCCESS_ATTRACTOR_REQUIRES_SUCCESS_AND_FAILURE")
    n = len(ordinals)
    n_attractor = max(1, round(n * POLICY["success_attractor_fraction"]))
    n_contrast = max(1, round(n * POLICY["boundary_contrast_fraction"]))
    n_explore = n - n_attractor - n_contrast
    if n_explore < 0:
        n_contrast = n - n_attractor
        n_explore = 0
    roles = (["attractor"] * n_attractor + ["contrast"] * n_contrast
             + ["explore"] * n_explore)
    pools = {"attractor": attractors, "contrast": contrasts, "explore": exploration}
    cursors = defaultdict(int)
    result = []
    for ordinal, role in zip(ordinals, roles):
        candidates = pools[role] or attractors
        # Deterministic round-robin prevents a single high-frequency root
        # from monopolizing the curriculum.
        index = cursors[role] % len(candidates)
        selected = candidates[index]
        cursors[role] += 1
        result.append([ordinal, selected["key"], next(iter(selected["labels"]))])
    return result
