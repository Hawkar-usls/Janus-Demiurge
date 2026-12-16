"""Research-only adaptive aperture. No MAAT or production authority."""
from dataclasses import dataclass, replace
import math

ARMS = ("REPLAY", "EWC_MAS", "PCGRAD", "PARETO")
MIN_RISK = 0.0005
MAX_RESEARCH_RISK = 0.005

@dataclass(frozen=True)
class Aperture:
    research_risk: float = MIN_RISK
    stagnation: int = 0
    samples: tuple = (0, 0, 0, 0)
    rewards: tuple = (0.0, 0.0, 0.0, 0.0)
    epoch: int = 0

def advance(state, *, arm, fresh, acquired, retained, degraded, evidence_id):
    """Use only source-bound development observations, never MAAT holdouts.

    Caller must ensure durable evidence identity and deduplicate evidence_id.
    """
    if arm not in ARMS or not isinstance(evidence_id, str) or len(evidence_id) < 16:
        raise ValueError("INVALID_SOURCE_BOUND_OBSERVATION")
    if not all(isinstance(v, bool) for v in (fresh, acquired, retained, degraded)):
        raise ValueError("INVALID_OBSERVATION")
    if degraded and retained:
        raise ValueError("CONTRADICTORY_RETENTION")
    if not fresh:
        return state
    i = ARMS.index(arm)
    counts = list(state.samples)
    rewards = list(state.rewards)
    counts[i] += 1
    reward = -1.0 if degraded or not retained else (1.0 if acquired else 0.0)
    rewards[i] += reward
    stalled = 0 if acquired and retained else state.stagnation + 1
    if degraded or not retained:
        risk = max(MIN_RISK, state.research_risk * 0.5)
    elif acquired:
        risk = max(MIN_RISK, state.research_risk * 0.85)
    elif stalled >= 3:
        risk = min(MAX_RESEARCH_RISK, state.research_risk * 1.25)
    else:
        risk = state.research_risk
    return replace(state, research_risk=risk, stagnation=stalled,
                   samples=tuple(counts), rewards=tuple(rewards),
                   epoch=state.epoch + 1)

def select_arm(state):
    """Deterministic UCB research allocation, not gambling."""
    if len(state.samples) != len(ARMS) or len(state.rewards) != len(ARMS):
        raise ValueError("INVALID_STATE")
    for i, count in enumerate(state.samples):
        if count == 0:
            return ARMS[i]
    total = sum(state.samples)
    scores = [state.rewards[i] / count +
              math.sqrt(2.0 * math.log(total) / count)
              for i, count in enumerate(state.samples)]
    return ARMS[max(range(len(ARMS)), key=lambda i: (scores[i], -i))]

def proposal(state):
    """Research budget only: cannot grant weight promotion."""
    if not (MIN_RISK <= state.research_risk <= MAX_RESEARCH_RISK):
        raise ValueError("INVALID_APERTURE")
    return {"arm": select_arm(state), "research_risk": state.research_risk,
            "epoch": state.epoch, "authority": False,
            "production_promotion": False, "independent_exam": False,
            "maat_threshold_unchanged": MIN_RISK}
