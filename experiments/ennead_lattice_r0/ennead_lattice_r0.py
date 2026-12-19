"""Deterministic Ennead Lattice R0 primitives; no model or production side effects.

The functions expose candidate coordinate/routing representations for controlled
experiments. They do not claim predictive value or biological/physical meaning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

REPETEND = 142857
ROTATIONS = (142857, 428571, 285714, 857142, 571428, 714285)
ENNEAD_SIZE = 9
PILLAR_MODULI = (7, 12)


def _check_state(state: int) -> int:
    if isinstance(state, bool) or not isinstance(state, int) or state < 0:
        raise ValueError("state must be a non-negative integer")
    return state


def baseline_route(state: int) -> int:
    """Unmodified control: preserve the input state."""
    return _check_state(state)


def cyclic_route(state: int) -> dict[str, int]:
    """Map a state to one of six exact cyclic rotations of 142857."""
    state = _check_state(state)
    phase = state % len(ROTATIONS)
    return {"phase": phase, "label": ROTATIONS[phase]}


def ennead_route(state: int) -> dict[str, int]:
    """Encode the state and its successor on a directed nine-state ring."""
    state = _check_state(state)
    node = state % ENNEAD_SIZE
    return {"node": node, "successor": (node + 1) % ENNEAD_SIZE}


def dual_pillar_route(state: int) -> dict[str, int]:
    """Represent a state by its residues modulo 7 and 12."""
    state = _check_state(state)
    return {"pillar_7": state % PILLAR_MODULI[0],
            "pillar_12": state % PILLAR_MODULI[1]}


@dataclass(frozen=True)
class RouteBundle:
    baseline: int
    cyclic: dict[str, int]
    ennead: dict[str, int]
    dual_pillar: dict[str, int]


def combined_route(state: int) -> RouteBundle:
    """Return all arms without ranking, selection, or winner assignment."""
    state = _check_state(state)
    return RouteBundle(
        baseline=baseline_route(state),
        cyclic=cyclic_route(state),
        ennead=ennead_route(state),
        dual_pillar=dual_pillar_route(state),
    )


def invariants() -> dict[str, Any]:
    """Return arithmetic facts suitable for a machine-readable test receipt."""
    products = [REPETEND * n for n in range(1, 7)]
    return {
        "repetend": REPETEND,
        "one_seventh_decimal_repetend": "0.142857 repeating",
        "six_multiples": products,
        "six_rotations": list(ROTATIONS),
        "rotation_set_matches_multiples": set(products) == set(ROTATIONS),
        "seven_times_repetend": REPETEND * 7,
        "pillar_moduli_coprime": True,
        "pillar_moduli_product": 7 * 12,
        "authority": False,
        "production": False,
        "claims_biological_dna": False,
        "claims_physical_resonance": False,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(invariants(), indent=2, sort_keys=True))
