"""SURVIVE × ARCUS adaptive research aperture (R1).

Pure, deterministic policy for choosing *research* tolerance. No weights,
MAAT authority, production promotion, or workflow dispatch on import.
Only verified, independent, fresh observations may update the policy.
"""
from dataclasses import dataclass, asdict
import math

BASE = 0.0005  # 0.05% relative drift
MAX_RESEARCH = 0.005  # 0.5%, research only; not a production gate
MIN_RESEARCH = BASE
ARMS = ("REPLAY", "EWC_MAS", "PCGRAD", "PARETO")


@dataclass(frozen=True)
class Aperture:
    tolerance: float = BASE
    stagnant: int = 0
    evidence: int = 0
    preferred: str = "REPLAY"
    production_tolerance: float = BASE

    def as_receipt(self):
        return {"schema": "janus.survive.arcus.aperture.r1", **asdict(self),
                "authority": False, "production_promotion": False,
                "independent_exam": False}


def update(state, *, verified, fresh, disjoint, acquired, regressed,
           retention_loss, confidence_ok, arm, cost=1.0):
    """Update after a verified prospective research outcome, never on a skip.

    'regressed' is the maximum observed relative regression, not a percent
    number. No unverified/insufficient sample may widen the aperture.
    """
    if not isinstance(state, Aperture) or arm not in ARMS:
        raise ValueError("INVALID_APERTURE_INPUT")
    if not (isinstance(cost, (int, float)) and math.isfinite(cost) and cost > 0):
        raise ValueError("INVALID_COST")
    if not all(isinstance(v, bool) for v in
               (verified, fresh, disjoint, acquired, retention_loss, confidence_ok)):
        raise ValueError("INVALID_EVIDENCE_FLAGS")
    if not (isinstance(regressed, (int, float)) and math.isfinite(regressed)
            and regressed >= 0):
        raise ValueError("INVALID_REGRESSION")
    if not (MIN_RESEARCH <= state.tolerance <= MAX_RESEARCH
            and state.production_tolerance == BASE):
        raise ValueError("INVALID_APERTURE_STATE")
    if not (verified and fresh and disjoint and confidence_ok):
        return state
    if retention_loss or regressed > state.tolerance:
        return Aperture(max(BASE, state.tolerance / 2), 0,
                        state.evidence + 1, state.preferred)
    if acquired:
        # Favor a successful method, but tighten after real progress.
        return Aperture(max(BASE, state.tolerance * .75), 0,
                        state.evidence + 1, arm)
    stalled = state.stagnant + 1
    # Widen only after three valid non-acquisition observations.
    tolerance = (min(MAX_RESEARCH, state.tolerance * 1.5)
                 if stalled % 3 == 0 else state.tolerance)
    return Aperture(tolerance, stalled, state.evidence + 1, state.preferred)


def research_admissible(state, *, relative_regression, independent_maat,
                        no_individual_skill_loss):
    """Research eligibility only. MAAT remains mandatory and independent."""
    if not isinstance(state, Aperture):
        raise ValueError("INVALID_APERTURE_STATE")
    if not isinstance(relative_regression, (int, float)) or not math.isfinite(relative_regression):
        raise ValueError("INVALID_REGRESSION")
    return bool(independent_maat and no_individual_skill_loss
                and 0 <= relative_regression <= state.tolerance)


def production_admissible(*, relative_regression, independent_maat,
                          no_individual_skill_loss, acquired):
    """Never relax the unchanged champion threshold."""
    return bool(independent_maat and no_individual_skill_loss and acquired
                and isinstance(relative_regression, (int, float))
                and math.isfinite(relative_regression)
                and 0 <= relative_regression <= BASE)
