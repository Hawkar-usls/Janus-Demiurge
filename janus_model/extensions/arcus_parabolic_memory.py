"""ARCUS F-037 normalized finite-memory kernels.

Research-only mathematical operators. No model, checkpoint, optimizer,
scheduler, CHAMPION, or production authority is accessed or modified.
"""
from __future__ import annotations
import math

SHAPES = ("rectangular", "triangular", "parabolic")

def _positive_finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(name)
    return float(value)

def kernel_value(shape: str, age: float, horizon: float) -> float:
    """Evaluate a unit-mass kernel on age in [0, horizon]; zero outside."""
    t = _positive_finite(horizon, "HORIZON")
    if isinstance(age, bool) or not isinstance(age, (int, float)) or not math.isfinite(age):
        raise ValueError("AGE")
    a = float(age)
    if a < 0 or a > t:
        return 0.0
    x = a / t
    if shape == "rectangular":
        return 1.0 / t
    if shape == "triangular":
        return 2.0 * (1.0 - x) / t
    if shape == "parabolic":
        return 1.5 * (1.0 - x*x) / t
    raise ValueError("UNKNOWN_KERNEL")

def mean_age(shape: str, horizon: float) -> float:
    t = _positive_finite(horizon, "HORIZON")
    if shape == "rectangular":
        return t / 2.0
    if shape == "triangular":
        return t / 3.0
    if shape == "parabolic":
        return 3.0 * t / 8.0
    raise ValueError("UNKNOWN_KERNEL")

def horizon_for_equal_mean_age(shape: str, target_mean_age: float) -> float:
    mu = _positive_finite(target_mean_age, "TARGET_MEAN_AGE")
    if shape == "rectangular":
        return 2.0 * mu
    if shape == "triangular":
        return 3.0 * mu
    if shape == "parabolic":
        return 8.0 * mu / 3.0
    raise ValueError("UNKNOWN_KERNEL")

def design_identifiability_audit() -> dict:
    """Detect that equal unit mass + equal support length are the same constraint.

    With all three kernels normalized to unit integral, fixing the same T also
    fixes both mass and length. These cannot be counted as independent exams.
    """
    return {
        "equal_mass_constraint": "integral(K, 0..T) == 1",
        "equal_length_constraint": "T is identical across kernels",
        "constraints_independent": False,
        "status": "HOLD_DESIGN_NON_IDENTIFIABLE",
        "reason": "All kernels are unit-mass by definition; if T is also common, the equal-mass and equal-length arms are the same configuration.",
        "required_before_behavioral_comparison": "Pre-register a distinct amplitude/scale control or collapse the duplicate arms; do not select a winner retrospectively.",
    }
