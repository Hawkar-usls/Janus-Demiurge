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

def replay_journal(observations):
    """Reconstruct research policy from durable, unique, source-bound events.

    Observations are chronologically ordered development receipts. Duplicate
    IDs and out-of-order ordinals fail closed. No heldout metrics are accepted.
    """
    seen = set()
    state = Aperture()
    previous = -1
    for event in observations:
        if set(event) != {"evidence_id", "ordinal", "arm", "fresh",
                          "acquired", "retained", "degraded"}:
            raise ValueError("UNEXPECTED_EVIDENCE_FIELDS")
        identity = event["evidence_id"]
        ordinal = event["ordinal"]
        if identity in seen or type(ordinal) is not int or ordinal <= previous:
            raise ValueError("REPLAY_OR_OUT_OF_ORDER_EVIDENCE")
        seen.add(identity)
        previous = ordinal
        state = advance(state, **{k: v for k, v in event.items()
                                   if k != "ordinal"})
    return state


def shadow_from_worker_receipts(receipts):
    """Conservative retrospective diagnostics from existing R6C worker receipts.

    Worker fit-only acceptance is NOT proof of acquisition or retention.
    Consequently it must not enlarge the aperture. This is a shadow witness,
    not a learning decision or an independent MAAT result.
    """
    records = []
    for ordinal, row in enumerate(receipts):
        if set(row) != {"evidence_id", "arm", "accepted_steps", "proposed_steps"}:
            raise ValueError("UNEXPECTED_WORKER_FIELDS")
        if row["arm"] not in ("FIXED", "ADAPTIVE", "PARETO"):
            raise ValueError("UNKNOWN_R6C_ARM")
        accepted, proposed = row["accepted_steps"], row["proposed_steps"]
        if type(accepted) is not int or type(proposed) is not int or not 0 <= accepted <= proposed:
            raise ValueError("INVALID_WORKER_COUNTS")
        # Neither acquisition nor retention can be inferred from fit acceptance.
        records.append({"evidence_id": row["evidence_id"], "ordinal": ordinal,
                        "arm": "PARETO", "fresh": False,
                        "acquired": False, "retained": True, "degraded": False})
    state = replay_journal(records)
    return {"observations": records, "policy": proposal(state),
            "mode": "SHADOW_UNVERIFIED_OUTCOMES",
            "source_arm_semantics": "R6C_ARMS_NOT_BANDIT_ARMS__NO_REWARD_UPDATE",
            "authority": False, "production_promotion": False}

def adaptive_weights(state):
    """Observable normalized bandit weights from *verified* research receipts."""
    if len(state.samples) != len(ARMS) or len(state.rewards) != len(ARMS):
        raise ValueError("INVALID_STATE")
    if any(type(n) is not int or n < 0 for n in state.samples):
        raise ValueError("INVALID_COUNTS")
    if any(not math.isfinite(float(v)) for v in state.rewards):
        raise ValueError("INVALID_REWARDS")
    total = sum(state.samples)
    scores = []
    for n, reward in zip(state.samples, state.rewards):
        # Prior prevents zero evidence from appearing as a proven winner.
        mean = reward / n if n else 0.0
        exploration = math.sqrt(2.0 * math.log(total + 1) / (n + 1))
        scores.append(mean + exploration)
    shift = max(scores)
    exp = [math.exp(v - shift) for v in scores]
    denominator = math.fsum(exp)
    return {arm: weight / denominator for arm, weight in zip(ARMS, exp)}

def verified_policy(journal):
    """Recompute weights and research aperture from immutable event history."""
    state = replay_journal(journal)
    return {"weights": adaptive_weights(state), **proposal(state),
            "source_events": state.epoch, "research_only": True}
