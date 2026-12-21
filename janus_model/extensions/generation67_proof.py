"""Generation 67 preregistration and fail-closed evidence status.

This adapter cannot mint a positive MAAT attestation. Only independently
implemented measurement adapters, bound to this immutable plan, may eventually
supply the five exams. Do not mistake an eligible local candidate for a pass.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

from janus_model import eval_contract

PROTOCOL = Path("janus_model/contracts/JANUS_GENERATION_67_PROTOCOL_R1.json")
PROTOCOL_BLOB = "86d504270a4fd0df175197325dd96bfdb9a256a8"
EXAMS = ("ACQUISITION", "RETENTION", "APPLICATION", "HEREDITY", "AUTONOMY")
STATUS = Path("runtime/organic-continuity/generation67-proof.json")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def blob_sha(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def load_protocol(root=Path(".")):
    raw = (root / PROTOCOL).read_bytes()
    require(blob_sha(raw) == PROTOCOL_BLOB, "G67_PROTOCOL_BLOB_DRIFT")
    p = json.loads(raw)
    require(p["schema"] == "janus.native.generation67.prospective_development_protocol.v1"
            and set(p["exams"]) == set(EXAMS)
            and p["decision"]["required_exams"] == list(EXAMS)
            and p["decision"]["all_pass_required"] is True
            and p["decision"]["existing_seven_organic_continuity_exams_still_mandatory"] is True
            and p["decision"]["automatic_weight_promotion"] is False
            and p["decision"]["production_authority"] is False,
            "G67_PROTOCOL_CONTRACT")
    frozen = p["frozen_contracts"]
    current = eval_contract.contract_identity(root / eval_contract.DEFAULT_ANCHOR.relative_to(
        Path(eval_contract.__file__).resolve().parents[1]))
    require(current["contract_sha256"] == frozen["evaluation_contract_sha256"]
            and current["anchor"]["sha256"] == frozen["anchor_sha256"]
            and eval_contract.VERIFIED_NONREGRESSION_NOISE_FRACTION ==
                frozen["protected_relative_regression_max"]
            and eval_contract.MIN_MEANINGFUL_IMPROVEMENT_FRACTION ==
                frozen["meaningful_relative_nll_gain_min"],
            "G67_EVALUATION_CONTRACT_DRIFT")
    law = root / "janus_model/contracts/LAW_OF_ORGANIC_CONTINUITY.json"
    require(blob_sha(law.read_bytes()) == frozen["law_git_blob"], "G67_ORGANIC_LAW_DRIFT")
    return p


def aggregate(exams):
    """Structural decision only: caller must verify evidence independently."""
    require(set(exams) == set(EXAMS), "G67_EXAM_COVERAGE")
    values = [exams[k]["status"] for k in EXAMS]
    require(all(x in ("PASS", "FAIL", "HOLD") for x in values), "G67_EXAM_STATUS")
    return "FAIL" if "FAIL" in values else "PASS" if all(x == "PASS" for x in values) else "HOLD"


def base_exams():
    reasons = {
        "ACQUISITION": "NO_INDEPENDENT_FUTURE_ACQUISITION_PANEL",
        "RETENTION": "NO_INDEPENDENT_PROTECTED_SKILL_REPLAY",
        "APPLICATION": "NO_INDEPENDENT_DISJOINT_APPLICATION_PANEL",
        "HEREDITY": "NO_CANDIDATE_BOUND_DESCENDANT_COLD_RESTORE",
        "AUTONOMY": "NO_VERIFIED_AUTOMATIC_SUCCESSOR_CANDIDATE_CYCLE",
    }
    return {k: {"status": "HOLD", "reason": reasons[k]} for k in EXAMS}


def local_retention_alarm(receipt, limit):
    """Only negative evidence from the original local loss measurements.

    Passing local losses cannot be relabeled an independent PASS.
    """
    results = {}
    for name, baseline, candidate in (
            ("anchor", "incumbent_anchor_eval_loss", "candidate_anchor_eval_loss"),
            ("adaptive", "incumbent_eval_loss", "candidate_eval_loss")):
        a, b = receipt.get(baseline), receipt.get(candidate)
        if (type(a) in (int, float) and type(b) in (int, float)
                and math.isfinite(a) and math.isfinite(b) and a > 0 and b >= 0):
            delta = (b - a) / a
            results[name] = {"relative_regression": delta, "limit": limit,
                             "violation": delta > limit}
    return results


def build_status(plan, state, actual_checkpoint, receipt=None, receipt_sha256=None):
    exam = base_exams()
    baseline = plan["baseline"]
    baseline_bound = (state.get("promotion_count") == baseline["generation"]
                      and state.get("checkpoint_sha256") == actual_checkpoint ==
                          baseline["checkpoint_sha256"]
                      and state.get("config") == baseline["configuration"])
    candidate_bound = False
    local = {}
    if receipt is not None:
        candidate_bound = (baseline_bound
                           and receipt.get("parent_checkpoint_sha256") ==
                               baseline["checkpoint_sha256"]
                           and isinstance(receipt.get("candidate_checkpoint_sha256"), str)
                           and len(receipt["candidate_checkpoint_sha256"]) == 64
                           and receipt["candidate_checkpoint_sha256"] != actual_checkpoint)
        if candidate_bound:
            local = local_retention_alarm(receipt, plan["frozen_contracts"]["protected_relative_regression_max"])
            if any(x["violation"] for x in local.values()):
                exam["RETENTION"] = {"status": "FAIL", "reason": "LOCAL_KNOWN_REGRESSION",
                                     "measurements": local}
    status = aggregate(exam)
    # No trusted positive evaluator is implemented. Never accept caller PASS flags.
    require(status != "PASS", "G67_POSITIVE_INDEPENDENT_ADAPTER_MISSING")
    report = {"schema": "janus.native.generation67.proof_status.v1",
              "protocol_git_blob": PROTOCOL_BLOB, "baseline_checkpoint_sha256": baseline["checkpoint_sha256"],
              "baseline_bound": baseline_bound, "candidate_bound": candidate_bound,
              "candidate_checkpoint_sha256": receipt.get("candidate_checkpoint_sha256") if receipt else None,
              "training_receipt_sha256": receipt_sha256, "run": os.getenv("GITHUB_RUN_ID"),
              "observed_working_generation": state.get("promotion_count"),
              "status": status, "exams": exam,
              "reason": "NO_INDEPENDENT_CANDIDATE_BOUND_MAAT_ADAPTER" if baseline_bound
                  else "FROZEN_BASELINE_NOT_ACTIVE_OR_STATE_MISMATCH",
              "local_measurements": local,
              "prospective_panel_planner": "AVAILABLE_SELECTION_ONLY__REQUIRES_VERIFIED_SOURCES_AND_INDEPENDENT_EXECUTION",
              "independent_exam": False, "development_proven": False,
              "production_authority": False, "gs_delta": 0}
    report["sha256"] = sha(report)
    return report


def runtime_status(root=Path("."), receipt=None, receipt_sha256=None):
    from janus_model.extensions.native_continuity import filehash
    p = load_protocol(root)
    state_path = root / p["baseline"]["model_state_path"]
    checkpoint = root / p["baseline"]["checkpoint_path"]
    state = json.loads(state_path.read_bytes()) if state_path.is_file() else {}
    actual = filehash(checkpoint) if checkpoint.is_file() else None
    return build_status(p, state, actual, receipt, receipt_sha256)
