"""DORMAMMU R1A: read-only replay of a pinned, actual MAAT gradient history.

No learned predictor, causal inference, repair, training or promotion authority.
The historical within-run next-step comparison is descriptive development evidence.
"""
import hashlib
import math
from fractions import Fraction

from janus_model.extensions import nimb_gradient_memory as nimb
from janus_model.extensions import tachyon_causal_memory as tachyon
from janus_model.extensions import temporal_address as t
from restored.ramanujan_proof_first_dispatcher import proof_first_evaluate

WINDOW = 8
Q = 0.75
MOCK_Q = ("0.25", "0.3125", "0.375", "0.4375", "0.5")


def lag_predictions(history):
    if not 1 <= len(history) <= WINDOW or any(
            type(x) not in (int, float) or not math.isfinite(x) or x < 0
            or x > 1e12 for x in history):
        raise ValueError("RAMANUJAN_HISTORY_BOUND")
    recent = list(reversed(history))
    def weighted(weights):
        return math.fsum(w*x for w, x in zip(weights, recent))/math.fsum(weights)
    theta = weighted([Q**(k*k) for k in range(len(recent))])
    gaussian = weighted([math.exp(math.log(Q)*k*k) for k in range(len(recent))])
    if not math.isclose(theta, gaussian, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("RAMANUJAN_EQUIVALENT_KERNEL")
    return {"last": recent[0], "mean": math.fsum(recent)/len(recent),
            "exponential": weighted([Q**k for k in range(len(recent))]),
            "theta_lag": theta, "gaussian_equivalent": gaussian}


def mock_features(small_fraction, cache):
    if small_fraction is None:
        return {"status": "UNKNOWN_MISSING_PRECLIP", "q": None, "values": None}
    if (type(small_fraction) not in (int, float) or not math.isfinite(small_fraction)
            or not 0 <= small_fraction <= 1):
        raise ValueError("RAMANUJAN_SMALL_FRACTION")
    q = MOCK_Q[min(4, int(small_fraction*4))]
    if q not in cache:
        values = {}
        for name in ("mock_theta_f", "mock_theta_omega"):
            receipt = proof_first_evaluate(name, q=q, precision="1e-8",
                proof_max_terms=32, allow_empirical_fallback=False)
            if receipt["status"] != "CERTIFIED_ERROR_BOUND":
                values[name] = {"status": "HOLD_CERTIFICATION", "receipt": receipt}
                continue
            # Float estimate is a feature only, not the exact rational certificate.
            estimate = receipt["proof_receipt"]["estimate"]
            if not math.isfinite(estimate):
                raise ValueError("RAMANUJAN_ESTIMATE")
            values[name] = {"status": "CERTIFIED_SERIES_FEATURE_ESTIMATE",
                            "estimate": estimate, "receipt": receipt}
        cache[q] = values
    return {"status": "NUMERICAL_FEATURES_ONLY", "q": q,
            "values": {k: {"status": v["status"], "estimate": v.get("estimate")}
                       for k, v in cache[q].items()}}


def replay(payload, *, expected, parent_sha256):
    # Existing original consumer verifies every row against independent pins.
    plan = tachyon.freeze_plan_from_pinned_archive(payload, expected=expected,
        parent_sha256=parent_sha256, base_lr=0.0003, seed=20261211, steps=240)
    archive = nimb.unpack(payload)
    if not 2 <= archive["steps"] <= 512:
        raise ValueError("RAMANUJAN_STEPS")
    norms, rows, cache = [], [], {}
    errors = {k: [] for k in ("last", "mean", "exponential", "theta_lag",
                              "gaussian_equivalent")}
    pending = None
    for i in range(archive["steps"]):
        pre, terminal = archive["rows"][2*i:2*i+2]
        actual = terminal["preclip_norm"]
        if type(actual) not in (int, float) or not math.isfinite(actual) or not 0 <= actual <= 1e12:
            raise ValueError("RAMANUJAN_NORM")
        # Score only the preceding prefix forecast against the next observed norm.
        if pending is not None:
            for name, prediction in pending.items():
                errors[name].append(abs(actual-prediction))
        norms.append(float(actual))
        pending = lag_predictions(norms[-WINDOW:])
        obs = [p["small_fraction"] for p in pre.get("parameters", [])
               if p.get("state") == "OBSERVED"] if pre["status"] == "OBSERVATION_ONLY" else []
        small = math.fsum(obs)/len(obs) if obs else None
        rows.append({"ordinal": i+1, "preclip_sha256": pre["sha256"],
                     "terminal_sha256": terminal["sha256"],
                     "observed_norm": actual, "small_fraction": small,
                     "next_step_forecast": pending,
                     "mock": mock_features(small, cache)})
    score = {name: math.fsum(v)/len(v) for name, v in errors.items()}
    return t.seal({"schema": "janus.dormammu.ramanujan.r1a.replay.v1",
        "status": "HISTORICAL_DESCRIPTIVE_REPLAY_ONLY", "archive_sha256": archive["sha256"],
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "source_pins": dict(expected), "steps": archive["steps"],
        "rows_verified": len(archive["rows"]), "window": WINDOW, "lag_q": Q,
        "next_step_count": len(norms)-1, "mae": score, "rows": rows,
        "mock_certificate_cache": cache,
        "mock_predictive_utility": "HOLD_NO_PROSPECTIVE_EVALUATION",
        "plan_sha256": plan.get("sha256"), "authority_delta": 0,
        "training_authority": False, "promotion_authority": False,
        "dispatch_authority": False, "gs_delta": 0})
