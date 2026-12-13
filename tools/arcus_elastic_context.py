"""ARCUS bounded elastic context planning, independent of PyTorch.

No allocation or promotion authority. The execution budget is supplied by the
caller; the growth rule has no hard-coded list of terminal tiers.
"""
from math import isqrt, isfinite
from collections import Counter

def plan_context(parent, lengths, *, attention_pairs, checkpoint_limit):
    if type(parent) is not int or parent < 1:
        raise ValueError("ELASTIC_PARENT_BOUND")
    if type(attention_pairs) is not int or attention_pairs < 1:
        raise ValueError("ELASTIC_ATTENTION_BUDGET")
    if type(checkpoint_limit) is not int or checkpoint_limit < parent:
        raise ValueError("ELASTIC_CHECKPOINT_BOUND")
    cap=min(isqrt(attention_pairs),checkpoint_limit)
    if cap<parent:
        raise ValueError("ELASTIC_PARENT_EXCEEDS_BUDGET")
    lengths=list(lengths)
    if any(type(v) is not int or v<1 for v in lengths):
        raise ValueError("ELASTIC_INPUT_LENGTH")
    usable=[v for v in lengths if v<=cap]
    demand=max(usable,default=parent)
    chosen=parent
    while chosen<demand:
        chosen=min(chosen*2,cap)
    return {"parent":parent,"chosen":chosen,"execution_cap":cap,
            "checkpoint_limit":checkpoint_limit,"attention_pairs_budget":attention_pairs,
            "required_max":max(lengths,default=0),"observed_inputs":len(lengths),
            "extended_inputs":sum(parent<v<=chosen for v in lengths),
            "over_budget_inputs":sum(v>cap for v in lengths),
            "attention_pairs_at_capacity":chosen**2,
            "rule":"MINIMAL_DOUBLING_TIER_WITHIN_EXECUTION_BUDGET",
            "authority":False}


# Conservative initial research envelope, not an architectural limit.
BOOTSTRAP_CAP=512
REVIEW_CAP=1024
MIN_CLASS=6
MIN_ROOTS=3
MIN_GAIN=0.05
MAX_CPU_RATIO=2.0
MAX_PROCESS_RSS_KIB=1024**2

def recommend_budget(*, previous_cap, inherited_context, rows, peak_rss_kib,
                     observed_over_cap=0, review_cap=REVIEW_CAP):
    """Paired prospective observation; advisory only, never grants resources.

    Each row is a genuinely observed future task with two predictions from the
    same frozen model. CPU time is paired; RSS is a process-wide high-water
    mark (not attributable per arm). No data or malformed evidence => HOLD.
    """
    if (type(previous_cap) is not int or type(inherited_context) is not int
        or type(review_cap) is not int or not 1<=inherited_context<=previous_cap<=review_cap
        or type(observed_over_cap) is not int or observed_over_cap<0):
        raise ValueError("ARCUS_BUDGET_BOUNDS")
    out={"current_cap":previous_cap,"recommended_cap":previous_cap,
         "inherited_context":inherited_context,"review_cap":review_cap,
         "observed_over_cap":observed_over_cap,"peak_process_rss_kib":peak_rss_kib,
         "authority":False,"requires_independent_maat":True,
         "status":"HOLD_INSUFFICIENT_PAIRED_EVIDENCE"}
    if type(peak_rss_kib) is not int or peak_rss_kib<=0:return out
    valid=[];seen=set()
    for r in rows:
        if (r["target"] not in ("success","failure") or r["full"] not in ("success","failure")
            or r["fixed"] not in ("success","failure") or not isinstance(r["root"],str)
            or not isinstance(r["feature_key"],str) or type(r["tokens"]) is not int
            or not inherited_context<r["tokens"]<=previous_cap
            or any(type(r[k]) is not int or r[k]<=0 for k in ("full_cpu_ns","fixed_cpu_ns"))):
            raise ValueError("ARCUS_BUDGET_PAIRED_ROW")
        # Prevent repeated copies of the same feature/outcome from dominating.
        key=(r["feature_key"],r["target"])
        if key in seen:continue
        seen.add(key);valid.append(r)
    counts=Counter(r["target"] for r in valid)
    out.update(unique_rows=len(valid),class_counts=dict(counts),
               source_roots=len({r["root"] for r in valid}))
    if min(counts.get("success",0),counts.get("failure",0))<MIN_CLASS or out["source_roots"]<MIN_ROOTS:return out
    recalls={name:{c:sum(r[name]==c for r in valid if r["target"]==c)/counts[c]
                   for c in ("success","failure")} for name in ("full","fixed")}
    gain=sum(recalls["full"][c]-recalls["fixed"][c] for c in counts)/2
    ratio=sum(r["full_cpu_ns"] for r in valid)/sum(r["fixed_cpu_ns"] for r in valid)
    if not isfinite(gain) or not isfinite(ratio):return out
    out.update(balanced_accuracy_gain=gain,per_class_recall=recalls,
               paired_cpu_ratio=ratio,policy_thresholds={"minimum_gain":MIN_GAIN,
               "max_cpu_ratio":MAX_CPU_RATIO,"max_process_rss_kib":MAX_PROCESS_RSS_KIB})
    if (gain<=0 or ratio>MAX_CPU_RATIO or peak_rss_kib>MAX_PROCESS_RSS_KIB
        or any(recalls["full"][c]<recalls["fixed"][c] for c in counts)):
        out.update(status="RECOMMEND_REDUCE_OR_RETAIN_INHERITED_FLOOR",
                   recommended_cap=max(inherited_context,previous_cap//2))
    elif gain>=MIN_GAIN and observed_over_cap>0 and previous_cap<review_cap:
        out.update(status="RECOMMEND_ONE_STEP_EXPLORATION_PENDING_MAAT",
                   recommended_cap=min(previous_cap*2,review_cap))
    else:out["status"]="RETAIN_NO_JUSTIFIED_BUDGET_GROWTH"
    return out
