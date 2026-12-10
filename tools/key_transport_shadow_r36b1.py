"""Shadow transport ranking. No credentials, egress or production admission."""
from dataclasses import dataclass
import math
from collections import defaultdict

@dataclass(frozen=True)
class Gate:
    security: bool
    terms: bool
    billing: bool
    model: bool
    live: bool

def rank(observations, gates, remaining_credits, reserve=150, min_pairs=3):
    if type(remaining_credits) not in (int,float) or not math.isfinite(remaining_credits) or remaining_credits<0:
        raise ValueError("budget")
    if type(reserve) not in (int,float) or not math.isfinite(reserve) or reserve<0:
        raise ValueError("reserve")
    groups=defaultdict(list)
    ids=set()
    for x in observations:
        if x["id"] in ids: raise ValueError("duplicate evidence")
        ids.add(x["id"])
        if x["route"] not in gates: raise ValueError("unknown route")
        if type(x["correct"]) is not bool or type(x["delivered"]) is not bool: raise ValueError("outcome")
        if x["credits"] is not None and (type(x["credits"]) not in (int,float) or not math.isfinite(x["credits"]) or x["credits"]<0): raise ValueError("credits")
        if type(x["seconds"]) not in (int,float) or not math.isfinite(x["seconds"]) or x["seconds"]<=0: raise ValueError("seconds")
        if not x["pair_id"]: raise ValueError("pair")
        groups[x["route"]].append(x)
    rows={}
    for route,g in sorted(gates.items()):
        xs=groups[route]
        blocked=[k for k,v in vars(g).items() if v is not True]
        if not xs: blocked.append("NO_OBSERVATIONS")
        if any(x["credits"] is None for x in xs): blocked.append("COST_UNKNOWN")
        if len({x["pair_id"] for x in xs})!=len(xs): raise ValueError("duplicate pair in route")
        rows[route]={"n":len(xs),"blocked":blocked,"score":None,"predicted_cost":None}
    eligible=[r for r,v in rows.items() if not v["blocked"]]
    # Compare only the same benchmark pairs, with same verified model and task.
    common=set.intersection(*[{(x["pair_id"],x["model"],x["task"]) for x in groups[r]} for r in eligible]) if eligible else set()
    for route in eligible:
        row=rows[route]
        xs=[x for x in groups[route] if (x["pair_id"],x["model"],x["task"]) in common]
        if len(xs)<min_pairs:
            row["blocked"].append("INSUFFICIENT_MATCHED_EVIDENCE"); continue
        n=len(xs)
        p=(1+sum(x["correct"] and x["delivered"] for x in xs))/(2+n)
        cost=max(x["credits"] for x in xs)
        seconds=sum(x["seconds"] for x in xs)/n
        row["predicted_cost"]=cost
        if remaining_credits-reserve<cost:
            row["blocked"].append("RESERVE"); continue
        # Laplace-smoothed joint success; cost floor avoids zero-cost singularity.
        row["score"]=p/(max(cost,0.1)*max(seconds,0.1))
    ranked=sorted([r for r in rows if rows[r]["score"] is not None],key=lambda r:(-rows[r]["score"],r))
    return {"recommendation":ranked[0] if ranked else None,"matched_pairs":len(common),"rows":rows,"execution_authority":False}
