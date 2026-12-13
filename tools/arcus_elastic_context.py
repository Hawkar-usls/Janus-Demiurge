"""ARCUS bounded elastic context planning, independent of PyTorch.

No allocation or promotion authority. The execution budget is supplied by the
caller; the growth rule has no hard-coded list of terminal tiers.
"""
from math import isqrt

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
