"""Success-attractor curriculum for real, source-bound JANUS experience.

The learner gets more examples from verified success regions, while retaining
near-boundary failures and novel successes. No generated samples, no exam data,
no outcome leakage into features, and no admission/promotion authority.
"""
from collections import defaultdict
from tools.beacon_external_receiver import sha

OWN_REPOSITORY = "Hawkar-usls/Janus-Demiurge"


def scope_source_objects(objects):
    """Keep only verified live events originating in the canonical JANUS repo."""
    selected = []
    for obj in objects:
        identity = obj.get("identity") if isinstance(obj, dict) else None
        repository = identity.get("repository") if isinstance(identity, dict) else None
        if not isinstance(repository, str) or not repository:
            raise ValueError("SUCCESS_ATTRACTOR_SOURCE_REPOSITORY")
        if repository == OWN_REPOSITORY:
            selected.append(obj)
    return selected

POLICY = {
    "schema": "janus.success_attractor.curriculum.r1",
    "success_attractor_fraction": 0.60,
    "boundary_contrast_fraction": 0.25,
    "novel_success_fraction": 0.15,
    "cluster_jaccard_threshold": 0.50,
    "source": "VERIFIED_REAL_LIVE_EXPERIENCE_ONLY",
    "repository_scope": OWN_REPOSITORY,
    "synthetic_examples": False,
    "independent_exam": False,
    "training_admission": False,
    "production_promotion": False,
    "authority": False,
}


def _shingles(values):
    # Preserve local order; byte-set overlap alone would mistake unrelated
    # prompts that merely share common characters for the same attractor.
    if len(values) < 2:
        return {(tuple(values),)}
    return {tuple(values[i:i + 2]) for i in range(len(values) - 1)}


def _similarity(left, right):
    a, b = _shingles(left), _shingles(right)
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
    return {key: {**value, "key": key} for key, value in grouped.items()
            if len(value["labels"]) == 1}


def _success_centres(pool):
    successes = [v for v in pool.values() if "success" in v["labels"]]
    successes.sort(key=lambda v: (-len(v["roots"]), -len(v["row"]["feature"]), v["key"]))
    centres = []
    for item in successes:
        best, best_score = None, 0.0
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


def summarize_centres(rows):
    """Expose the evidence-derived success and attention centres in the plan."""
    pool = _pool(rows)
    centres = _success_centres(pool)
    weights = [(len(c["roots"]) ** 0.5) * (len(c["members"]) ** 0.5) for c in centres]
    total = sum(weights) or 1.0
    return {
        "schema": POLICY["schema"],
        "success_feature_count": sum("success" in v["labels"] for v in pool.values()),
        "failure_feature_count": sum("failure" in v["labels"] for v in pool.values()),
        "ambiguous_feature_count": len({sha(row["feature"]) for row in rows}) - len(pool),
        "centre_count": len(centres),
        "centres": [
            {
                "feature_sha256": c["key"],
                "distinct_source_roots": len(c["roots"]),
                "member_features": len(c["members"]),
                "attention_weight": round(weights[i], 6),
                "attention_share": round(weights[i] / total, 6),
            }
            for i, c in enumerate(centres)
        ],
        "policy": "ROOT_SUPPORT_X_FEATURE_COHERENCE__NO_MODEL_INTERNAL_ACTIVATION_CLAIM",
        "authority": False,
    }


def _ordered(pool, centres, target, role):
    candidates = [v for v in pool.values() if target in v["labels"]]
    if role == "attractor":
        centre_keys = {m["key"] for c in centres for m in c["members"]}
        candidates = [v for v in candidates if v["key"] in centre_keys]
        candidates.sort(key=lambda v: (-len(v["roots"]), -len(v["row"]["feature"]), v["key"]))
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
        n_contrast, n_explore = n - n_attractor, 0
    roles = (["attractor"] * n_attractor + ["contrast"] * n_contrast
             + ["explore"] * n_explore)
    pools = {"attractor": attractors, "contrast": contrasts, "explore": exploration}
    cursors = defaultdict(int)
    result = []
    for ordinal, role in zip(ordinals, roles):
        candidates = pools[role] or attractors
        selected = candidates[cursors[role] % len(candidates)]
        cursors[role] += 1
        result.append([ordinal, selected["key"], next(iter(selected["labels"]))])
    return result
