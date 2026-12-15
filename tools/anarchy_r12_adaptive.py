"""R1.2 risk planner over the R1.1 journal. Read-only, no network or actuator.
Time exposure is a bounded interpolation proxy, not proven continuous failure.
Dependency edges and repair outcomes are hypotheses, not causal proof.
"""
from anarchy_r11_journal import Journal
from collections import defaultdict
from fractions import Fraction

BAD = {"IMPAIRED", "CRITICAL"}

def analyze(journal, organs, dependencies, now, *, max_gap=900,
            min_interval=60, max_interval=3600, scenarios=(), free_units=None):
    if (type(now) is not int or any(type(x) is not int or x<=0 for x in
            (max_gap,min_interval,max_interval)) or min_interval>max_interval):
        raise ValueError("clock policy")
    inventory=set(organs)
    if not inventory or any(o not in inventory or any(p not in inventory for p in ps)
                            for o,ps in dependencies.items()):
        raise ValueError("explicit dependency inventory required")
    # Consistent read transaction across the hash chain and evidence.
    journal.db.execute("BEGIN")
    try:
        head, snapshot, evidence=journal.read()
        rows=journal.db.execute("SELECT body FROM history ORDER BY seq").fetchall()
        journal.db.execute("COMMIT")
    except BaseException:
        journal.db.execute("ROLLBACK")
        raise
    import json
    epochs=[json.loads(r[0]) for r in rows]
    if epochs and now<epochs[-1]["now"]:
        raise ValueError("clock precedes journal")
    events=defaultdict(list)
    for key,e in evidence.items():
        if e["organ"] in inventory:
            events[e["organ"]].append((e["observed_at"],e["state"],key))
    # Unknown/absent observation epochs break continuity; never fill missing gaps.
    breaks=defaultdict(list)
    for ep in epochs:
        for organ in ep["report"]["unknown"]:
            breaks[organ].append(ep["now"])
    metrics={}
    active=set()
    for organ in sorted(inventory):
        es=sorted(events[organ])
        duration=0
        recurrences=0
        previous_bad=False
        for i,(ts,state,key) in enumerate(es):
            if state in BAD and not previous_bad:
                recurrences+=1
            previous_bad=state in BAD
            if i:
                pt,ps,_=es[i-1]
                if ps in BAD and state in BAD and 0<ts-pt<=max_gap and not any(pt<b<=ts for b in breaks[organ]):
                    duration+=ts-pt
        fresh=bool(es and 0<=now-es[-1][0]<=max_gap and
                   not any(b>=es[-1][0] for b in breaks[organ]))
        state=es[-1][1] if fresh else "UNKNOWN"
        if state in BAD: active.add(organ)
        interval=min_interval if state in BAD else min(max_interval,max_gap) if state=="UNKNOWN" else max_interval
        metrics[organ]={"bounded_exposure_seconds":duration,"state":state,
                        "episodes_observed":recurrences,"suggested_next_check_seconds":interval,
                        "last_receipt":es[-1][2] if es else None}
    def upstream(o):
        seen=set(); stack=list(dependencies.get(o,()))
        while stack:
            p=stack.pop()
            if p not in seen:
                seen.add(p);stack.extend(dependencies.get(p,()))
        return seen
    paths={o:upstream(o) for o in inventory}
    roots=sorted(o for o in active if not (paths[o]&active))
    cyclic=sorted(o for o in active if o in paths[o])
    exposure={o:sorted(paths[o]&active) for o in sorted(inventory)}
    # Forecast only conditional scenario bounds in future organ-seconds.
    # Candidate recovery times are caller assumptions, never predicted facts.
    results=[]
    for s in scenarios:
        name=s["name"]; cost=s["cost_units"]; horizon=s["horizon_seconds"]; repairs=s["repairs"]
        if (type(cost) is not int or cost<=0 or type(horizon) is not int or horizon<=0
                or any(o not in active or type(t) is not int or not 0<=t<=horizon for o,t in repairs.items())):
            raise ValueError("invalid scenario")
        avoided=sum(horizon-t for t in repairs.values())
        results.append({"name":name,"assumed_avoided_organ_seconds":avoided,
                        "assumed_remaining_organ_seconds":len(active)*horizon-avoided,
                        "horizon_seconds":horizon,"cost_units":cost,
                        "efficiency":str(Fraction(avoided,cost)),
                        "budget_status":"UNKNOWN" if free_units is None else
                          "WITHIN_ASSUMED_BUDGET" if cost<=free_units else "OVER_ASSUMED_BUDGET",
                        "authority":False})
    if free_units is not None and (type(free_units) is not int or free_units<0):
        raise ValueError("invalid assumed free budget")
    results.sort(key=lambda r:(-Fraction(r["efficiency"]),r["name"]))
    return {"schema":"janus.anarchy.r1.2.plan","mode":"SHADOW_ONLY",
            "journal_head":head,"legacy_epoch_debt":snapshot.debt,"organs":metrics,
            "candidate_upstream_roots":roots,"cyclic_active":cyclic,"dependency_exposure":exposure,
            "causal_status":"HYPOTHESIS_ONLY","scenarios":results,
            "forecast_status":"CONDITIONAL_NOT_CALIBRATED",
            "learning_candidates":[{"organ":o,"observed_episodes":m["episodes_observed"],
                "action":"REVIEW_RECURRENCE","authority":False} for o,m in metrics.items() if m["episodes_observed"]>1],
            "budget_authority":"NONE","native_admission":False,"admission":"HOLD",
            "paid_calls":0,"external_effects":0,"gs_delta":0}

def self_test():
    import tempfile, hmac
    from pathlib import Path
    from anarchy_r11_journal import canonical
    secret=b"synthetic-test-fixture"
    def verify(raw,proof):
        return isinstance(proof,str) and hmac.compare_digest(hmac.new(secret,raw,"sha256").hexdigest(),proof)
    def env(o,s,t):
        p=dict(organ=o,state=s,observed_at=t,source="fixture",event_id=f"{o}-{t}")
        return dict(payload=p,proof=hmac.new(secret,canonical(p).encode(),"sha256").hexdigest())
    def experiment(times):
        with tempfile.TemporaryDirectory() as d:
            j=Journal(Path(d)/"j.sqlite");head="GENESIS"
            for t in times:
                head,_=j.step(head,t,[env("A","CRITICAL",t),env("B","FLOW",t)],verify,["A","B"])
            r=analyze(j,["A","B"],{"B":["A"]},times[-1],
                      scenarios=[dict(name="repair A",cost_units=2,horizon_seconds=100,repairs={"A":20})])
            assert r["candidate_upstream_roots"]==["A"] and r["dependency_exposure"]["B"]==["A"]
            assert r["organs"]["B"]["bounded_exposure_seconds"]==0
            assert r["scenarios"][0]["efficiency"]=="40" and r["scenarios"][0]["budget_status"]=="UNKNOWN"
            assert r["paid_calls"]==r["external_effects"]==r["gs_delta"]==0
            assert r["organs"]["A"]["suggested_next_check_seconds"]<r["organs"]["B"]["suggested_next_check_seconds"]
            head,_=j.step(head,times[-1]+10,[],verify,["A","B"])
            unknown=analyze(j,["A","B"],{},times[-1]+10)
            assert unknown["organs"]["A"]["state"]=="UNKNOWN"
            head,_=j.step(head,times[-1]+20,[env("A","CRITICAL",times[-1]+20)],verify,["A","B"])
            after=analyze(j,["A","B"],{"A":["A"]},times[-1]+20)
            assert after["organs"]["A"]["bounded_exposure_seconds"]==r["organs"]["A"]["bounded_exposure_seconds"]
            assert after["cyclic_active"]==["A"] and not after["candidate_upstream_roots"]
            j.db.close()
            return r["organs"]["A"]["bounded_exposure_seconds"]
    assert experiment([100,200])==experiment([100,125,150,175,200])==100
    assert experiment([100,1100])==0
    print("ANARCHY R1.2 adaptive planning exam PASS (synthetic only)")

if __name__=="__main__":
    self_test()
