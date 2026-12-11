"""TACHYON R1.4E memory-value feature contract.
Storage/transport integrity is not causal utility. No score without real paired
evidence and a separately validated predictive model. No retention authority.
"""
import math
import re
from janus_model.extensions import temporal_address as t

SCHEMA = "janus.tachyon.memory_value.features.r14e.v1"
FEATURES = ("log_archive_bytes", "steps", "observed_parameter_fraction",
            "unknown_preclip_fraction", "mean_small_gradient_fraction",
            "mean_preclip_norm", "max_preclip_norm")
HEX = re.compile(r"[0-9a-f]{64}")


def _number(x, low=0.0, high=None):
    if type(x) not in (float, int) or not math.isfinite(x) or x < low or (
            high is not None and x > high):
        raise ValueError("MEMORY_VALUE_NUMBER")
    return float(x)


def features(archive, archive_bytes):
    # This is only a structural feature extractor. The caller must replay
    # the original NIMB remote ACK and source receipts before admission.
    if (not isinstance(archive, dict) or not t.verified(archive)
            or archive.get("schema") != "janus.nimb.maat.gradient_memory.v1"
            or type(archive.get("authority_delta")) is not int
            or archive["authority_delta"] != 0
            or archive.get("training_authority") is not False
            or archive.get("promotion_authority") is not False
            or type(archive_bytes) is not int or not 0 < archive_bytes <= 1024 * 1024):
        raise ValueError("MEMORY_VALUE_ARCHIVE")
    steps = archive.get("steps")
    rows = archive.get("rows")
    if type(steps) is not int or not 1 <= steps <= 512 or not isinstance(rows, list) or len(rows) != 2*steps:
        raise ValueError("MEMORY_VALUE_COVERAGE")
    identity = archive.get("training_identity_sha256")
    if not isinstance(identity, str) or not HEX.fullmatch(identity):
        raise ValueError("MEMORY_VALUE_IDENTITY")
    unknown = total = observed = 0
    small, norms = [], []
    for i in range(steps):
        pre, terminal = rows[2*i:2*i+2]
        for row, slot in ((pre, "preclip"), (terminal, "terminal")):
            if (not isinstance(row, dict) or not t.verified(row)
                    or row.get("schema") != "janus.maat.gradient_receipt.r14b.v1"
                    or row.get("ordinal") != i+1 or row.get("slot") != slot
                    or row.get("run_id") != archive.get("run")
                    or row.get("run_attempt") != archive.get("attempt")
                    or row.get("source_sha") != archive.get("source_sha")
                    or row.get("training_identity_sha256") != identity):
                raise ValueError("MEMORY_VALUE_ROW_BINDING")
        if terminal.get("status") != "STEP_COMPLETED":
            raise ValueError("MEMORY_VALUE_TERMINAL")
        norms.append(_number(terminal["preclip_norm"]))
        if pre.get("status") == "UNKNOWN_OBSERVER_ERROR":
            unknown += 1
            continue
        params = pre.get("parameters")
        if pre.get("status") != "OBSERVATION_ONLY" or not isinstance(params, list) or not 0 < len(params) <= 256:
            raise ValueError("MEMORY_VALUE_PARAMETERS")
        names = set()
        for p in params:
            name = p["name"]
            if not isinstance(name, str) or not name or name in names:
                raise ValueError("MEMORY_VALUE_PARAMETER_ID")
            names.add(name)
            total += 1
            state = p.get("state")
            if state == "OBSERVED":
                _number(p["rms"])
                small.append(_number(p["small_fraction"], high=1.0))
                observed += 1
            elif state not in ("FROZEN", "MISSING", "UNKNOWN_EMPTY_OR_NONFINITE", "UNKNOWN_NONFINITE_DERIVED"):
                raise ValueError("MEMORY_VALUE_PARAMETER_STATE")
    if archive.get("unknown_preclip_count") != unknown:
        raise ValueError("MEMORY_VALUE_UNKNOWN_COUNT")
    # Missing values are explicit, never filled with optimistic zeros.
    vector = [math.log1p(archive_bytes), float(steps),
              observed/total if total else None, unknown/steps,
              sum(small)/len(small) if small else None,
              sum(norms)/len(norms), max(norms)]
    return t.seal({"schema": SCHEMA, "archive_sha256": archive["sha256"],
                   "training_identity_sha256": identity, "feature_names": list(FEATURES),
                   "features": vector, "archive_bytes": archive_bytes,
                   "scope": "STRUCTURAL_FEATURES_NOT_CAUSAL_UTILITY",
                   "authority_delta": 0})


def memory_value_status(archive, archive_bytes):
    row = features(archive, archive_bytes)
    return {"status": "HOLD_NO_ATTESTED_PAIRED_MEMORY_UTILITY_MODEL",
            "feature_receipt": row, "expected_utility": None,
            "value_per_byte": None, "delete_authority": False,
            "training_authority": False, "promotion_authority": False}


# Separate feature/target domain: no legacy encoder defaults or legacy pickle.
EPISTEMIC_FEATURES_R19 = ("demand", "input_bytes", "compute_ns",
                          "reuse_ns", "setup_ns", "source_read_ns")


def epistemic_value_status_r19(plan, demand, source_read_ns):
    """Read-only typed feature receipt and analytical baseline, not an MLP fit.
    Source reads are measured common input costs, not counterfactual acquisition
    costs. No causal label or neural forecast is invented.
    """
    if (not isinstance(plan, dict) or not t.verified(plan)
            or plan.get("schema") != "janus.tachyon.utility.r18.plan.v1"
            or plan.get("scope") != "LOCAL_CONTROLLED_REUSE_ALREADY_ACQUIRED_INPUT"
            or plan.get("authority_delta") != 0 or plan.get("training_admission") is not False):
        raise ValueError("EPISTEMIC_PLAN")
    t.sha(plan["group"])
    if type(demand) is not int or not 1 <= demand <= 8192:
        raise ValueError("EPISTEMIC_DEMAND")
    size = plan["input_bytes"]
    if type(size) is not int or not 0 < size <= 262144:
        raise ValueError("EPISTEMIC_INPUT")
    cal = plan["calibration"]
    vals = [cal[k] for k in ("compute_ns", "reuse_ns", "setup_ns")]
    if any(type(v) is not int or not 0 <= v <= 10**12 for v in vals):
        raise ValueError("EPISTEMIC_COST")
    if source_read_ns is not None and (type(source_read_ns) is not int
                                     or not 0 <= source_read_ns <= 10**12):
        raise ValueError("EPISTEMIC_SOURCE_COST")
    compute, reuse, setup = vals
    return t.seal({"schema": "janus.tachyon.epistemic_value.features.r19.v1",
                   "plan_sha256": plan["sha256"], "group": plan["group"],
                   "feature_names": list(EPISTEMIC_FEATURES_R19),
                   "features": [demand, size, compute, reuse, setup, source_read_ns],
                   "analytic_local_utility_ns": demand*compute - setup - demand*reuse,
                   "source_cost_scope": "OBSERVED_SHARED_INPUT_COST_NOT_COUNTERFACTUAL",
                   "full_acquisition_utility_ns": None, "neural_prediction": None,
                   "status": "HOLD_NO_ADMITTED_CAUSAL_UTILITY_MODEL",
                   "training_admission": False, "authority_delta": 0, "gs_delta": 0})
