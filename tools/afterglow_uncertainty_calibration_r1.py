"""AFTERGLOW uncertainty calibration research adapter.

No training admission or SURVIVE/MAAT authority. Fit on past labeled
calibration observations only; predict on later unlabeled observations.
"""
from __future__ import annotations
import math
from datetime import date

SCHEMA = "AFTERGLOW_UNCERTAINTY_CALIBRATION_R1"
def _day(s):
    return date.fromisoformat(s).toordinal()

def _quantile(values, alpha):
    if not 0 < alpha < 1 or not values:
        raise ValueError("CALIBRATION_EMPTY_OR_ALPHA")
    x = sorted(values)
    k = math.ceil((len(x) + 1) * (1 - alpha))
    return x[min(len(x), max(1, k)) - 1]

def fit(rows, *, alpha=0.1, min_regime=32, drift_window_days=30,
        drift_ratio_limit=1.5):
    """rows: date, regime, predicted_gain, realized_gain, feature_vector.
    Chronological custody and nonempty finite vectors are mandatory.
    """
    if len(rows) < 64:
        raise ValueError("INSUFFICIENT_REAL_CALIBRATION")
    dates = [_day(r["date"]) for r in rows]
    if dates != sorted(dates):
        raise ValueError("NON_CHRONOLOGICAL_CALIBRATION")
    dim = len(rows[0]["feature_vector"])
    if dim < 1:
        raise ValueError("EMPTY_FEATURES")
    for r in rows:
        v = [r["predicted_gain"], r["realized_gain"], *r["feature_vector"]]
        if len(r["feature_vector"]) != dim or not all(math.isfinite(float(z)) for z in v):
            raise ValueError("INVALID_CALIBRATION_ROW")
    errors = [abs(r["predicted_gain"] - r["realized_gain"]) for r in rows]
    by_regime = {}
    for r, e in zip(rows, errors):
        by_regime.setdefault(str(r["regime"]), []).append(e)
    recent = [e for d, e in zip(dates, errors) if d >= dates[-1] - drift_window_days]
    earlier = [e for d, e in zip(dates, errors) if d < dates[-1] - drift_window_days]
    drift = bool(earlier and recent and
                 sum(recent) / len(recent) > drift_ratio_limit *
                 max(1e-9, sum(earlier) / len(earlier)))
    columns = list(zip(*(r["feature_vector"] for r in rows)))
    bounds = [(min(c), max(c)) for c in columns]
    return {"schema": SCHEMA, "alpha": alpha, "end_date": rows[-1]["date"],
            "n": len(rows), "global_radius": _quantile(errors, alpha),
            "regime_radii": {g: _quantile(e, alpha) for g, e in by_regime.items()
                             if len(e) >= min_regime},
            "feature_bounds": bounds, "drift_detected": drift,
            "native_admission": False, "survive": "UNCHANGED",
            "maat": "UNCHANGED"}

def predict(model, *, date_iso, regime, predicted_gain, feature_vector):
    if model["schema"] != SCHEMA or _day(date_iso) <= _day(model["end_date"]):
        raise ValueError("FUTURE_ONLY")
    if not math.isfinite(predicted_gain) or len(feature_vector) != len(model["feature_bounds"]):
        raise ValueError("INVALID_QUERY")
    ood = (str(regime) not in model["regime_radii"] or
           any(not math.isfinite(float(v)) or v < lo or v > hi
               for v, (lo, hi) in zip(feature_vector, model["feature_bounds"])))
    radius = max(model["global_radius"],
                 model["regime_radii"].get(str(regime), model["global_radius"]))
    # Conservative abstention: historical exchangeability is not assumed
    # under detected drift or outside observed feature/regime support.
    abstain = ood or model["drift_detected"]
    return {"predicted_gain": predicted_gain,
            "lower": predicted_gain - radius, "upper": predicted_gain + radius,
            "abstain": abstain,
            "reason": "UNKNOWN_CONDITIONS" if ood else
                      "TEMPORAL_DRIFT" if model["drift_detected"] else "CALIBRATED",
            "uncertainty_guarantee": "EMPIRICAL_ONLY_NO_SHIFT_COVERAGE_GUARANTEE",
            "native_admission": False}
