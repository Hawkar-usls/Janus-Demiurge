"""AURA x AKINATOR Markov curiosity allocator. Advisory-only; no trainer authority."""
from __future__ import annotations
from dataclasses import dataclass
from math import log
from typing import Mapping, Sequence

@dataclass(frozen=True)
class Question:
    name: str
    likelihood_yes: tuple[float, ...]
    cost: float = 0.0
    risk: float = 0.0

def normalize(values: Sequence[float]) -> tuple[float, ...]:
    if not values or any(v < 0 or v != v for v in values):
        raise ValueError("invalid belief")
    total = sum(values)
    if total <= 0:
        raise ValueError("zero belief mass")
    return tuple(v / total for v in values)

def posterior(prior: Sequence[float], likelihood: Sequence[float]) -> tuple[float, ...]:
    if len(prior) != len(likelihood) or any(not 0 <= v <= 1 for v in likelihood):
        raise ValueError("invalid likelihood")
    return normalize([p * l for p, l in zip(normalize(prior), likelihood)])

def entropy(p: Sequence[float]) -> float:
    return -sum(x * log(x) for x in normalize(p) if x > 0)

def information_gain(prior: Sequence[float], q: Question) -> float:
    p = normalize(prior)
    if len(q.likelihood_yes) != len(p) or any(not 0 <= x <= 1 for x in q.likelihood_yes):
        raise ValueError("invalid question")
    py = sum(a * b for a, b in zip(p, q.likelihood_yes))
    gain = entropy(p)
    for prob, likelihood in ((py, q.likelihood_yes), (1-py, tuple(1-x for x in q.likelihood_yes))):
        if prob > 0:
            gain -= prob * entropy(posterior(p, likelihood))
    return max(0.0, gain)

def propose(prior: Sequence[float], questions: Sequence[Question], budget: float,
            cost_weight: float = 1.0, risk_weight: float = 1.0) -> dict:
    """Return a ranked suggestion, never a training command or promotion decision."""
    if budget < 0 or cost_weight < 0 or risk_weight < 0:
        raise ValueError("invalid budget/weights")
    p = normalize(prior)
    ranked = []
    for q in questions:
        if q.cost < 0 or q.risk < 0:
            raise ValueError("invalid cost/risk")
        if q.cost > budget:
            continue
        gain = information_gain(p, q)
        ranked.append({"question": q.name, "gain": gain, "score": gain-cost_weight*q.cost-risk_weight*q.risk, "cost": q.cost})
    ranked.sort(key=lambda x: (-x["score"], x["question"]))
    winner = ranked[0] if ranked and ranked[0]["score"] > 0 else None
    return {"mode": "SHADOW_ADVISORY", "selected": winner, "ranked": ranked,
            "training_authorized": False, "generation_promotion_authorized": False,
            "evidence_authority": False}
