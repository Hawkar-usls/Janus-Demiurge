"""ANARCHY R1: pure shadow evaluator. No actuator or network authority."""
from dataclasses import dataclass, field
from typing import Mapping

REGISTRY = "https://github.com/Hawkar-usls/janus-meta-registry/blob/2345af8bd40f18cf4cf843e1b92fac01d94fdb89/data/ANARCHY.json"
STATES = {"HEALTHY", "FLOW", "IMPAIRED", "CRITICAL", "RECOVERED", "UNKNOWN"}

@dataclass(frozen=True)
class Observation:
    organ: str
    state: str
    receipt: str
    verified: bool = False

@dataclass(frozen=True)
class Snapshot:
    tick: int = -1
    debt: int = 0
    unrest: Mapping[str, int] = field(default_factory=dict)
    receipts: frozenset[str] = frozenset()
    critical_ticks: Mapping[str, int] = field(default_factory=dict)

def evaluate(previous: Snapshot, tick: int, observations, *, critical_threshold=3,
             collapse_threshold=14, dependencies=None, free_budget=0):
    """One monotonic observation epoch, not a wall-clock or native proof.
    Verified is an upstream contract, not independently authenticated here.
    Missing/duplicate observations cannot increase debt or authorize recovery.
    """
    if tick <= previous.tick:
        raise ValueError("nonmonotonic or replayed epoch")
    if not 1 <= critical_threshold <= 5 or collapse_threshold <= 0 or free_budget < 0:
        raise ValueError("invalid policy")
    dependencies = dependencies or {}
    unrest = dict(previous.unrest)
    durations = dict(previous.critical_ticks)
    seen = set(previous.receipts)
    known = set(unrest) | set(dependencies)
    accepted, unknown, flow, active, recovered = [], set(), [], [], []
    current = {}
    for obs in observations:
        if obs.state not in STATES or not obs.organ or not obs.receipt:
            raise ValueError("invalid observation")
        if obs.organ in current:
            raise ValueError("ambiguous multiple observations per organ")
        current[obs.organ] = obs
    known.update(current)
    for organ in sorted(known):
        obs = current.get(organ)
        if not obs or not obs.verified or obs.state == "UNKNOWN" or obs.receipt in seen:
            unknown.add(organ)
            continue
        seen.add(obs.receipt)
        accepted.append(obs.receipt)
        u = unrest.get(organ, 0)
        if obs.state == "FLOW":
            flow.append(organ)  # variation does not prove repair or impairment
            continue
        if obs.state == "RECOVERED":
            unrest[organ] = max(0, u-2)
            durations[organ] = 0
            if u > 0:
                recovered.append(organ)
        elif obs.state == "HEALTHY":
            # Healthy observation is not proof that a historical debt is resolved.
            continue
        else:
            unrest[organ] = min(5, max(critical_threshold, u+1) if obs.state == "CRITICAL" else u+1)
            if unrest[organ] >= critical_threshold:
                active.append(organ)
                durations[organ] = durations.get(organ, 0)+1
    debt = max(0, previous.debt + len(active) - len(recovered))
    # Dependency exposure is advisory only; do not manufacture downstream failure.
    exposure = {o: sorted(set(dependencies.get(o, ())) & set(active))
                for o in sorted(dependencies)}
    priorities = sorted(active, key=lambda o: (-durations.get(o,0),
                        -sum(o in v for v in exposure.values()), -unrest[o], o))
    forecast = None if not active else max(0, (collapse_threshold-debt+len(active)-1)//len(active))
    snapshot = Snapshot(tick, debt, unrest, frozenset(seen), durations)
    return snapshot, {"mode":"SHADOW_ONLY", "native_admission":False,
        "accepted_receipts":accepted, "unknown":sorted(unknown), "flow":flow,
        "critical":active, "recovered":recovered, "dependency_exposure":exposure,
        "repair_candidates":priorities[:free_budget], "quarantine_proposals":priorities,
        "system_debt":debt, "forecast_epochs_if_rate_persists":forecast,
        "threshold_reached":debt>=collapse_threshold, "paid_calls":0,
        "external_effects":0, "gs_delta":0}

def self_test():
    s = Snapshot()
    s,r = evaluate(s,0,[Observation("A","FLOW","f",True)])
    assert s.debt == 0 and r["flow"] == ["A"]
    s,r = evaluate(s,1,[Observation("A","CRITICAL","a",True)], dependencies={"B":["A"]})
    assert s.debt == 1 and r["dependency_exposure"]["B"] == ["A"] and "B" in r["unknown"]
    s,r = evaluate(s,2,[Observation("A","CRITICAL","b",True)],free_budget=1)
    assert s.debt == 2 and r["repair_candidates"] == ["A"]
    s,r = evaluate(s,3,[Observation("A","CRITICAL","b",True)])
    assert s.debt == 2 and "A" in r["unknown"]
    s,r = evaluate(s,4,[Observation("A","RECOVERED","c",False)])
    assert s.debt == 2
    s,r = evaluate(s,5,[Observation("A","RECOVERED","d",True)])
    assert s.debt == 1 and r["recovered"] == ["A"]
    s,r = evaluate(s,6,[])
    assert s.debt == 1 and "A" in r["unknown"]
    try:
        evaluate(s,6,[])
    except ValueError:
        pass
    else:
        raise AssertionError("epoch replay accepted")
    assert r["paid_calls"] == r["external_effects"] == r["gs_delta"] == 0
    assert r["native_admission"] is False
    print("ANARCHY R1 shadow self-test PASS; not native admission")

if __name__ == "__main__":
    self_test()
