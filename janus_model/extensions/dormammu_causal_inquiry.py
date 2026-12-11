"""R1B evidence inquiry on historical R1A; no diagnostic or repair authority."""
import math
from janus_model.extensions import temporal_address as t

REPORT_SHA = "e6fe2e66c64c3d359e8aab1dba628d0dc502a2f94d4835766e626962135a1511"


def freeze_question(*, report_sha, q_values, theta_mae, mean_mae):
    t.sha(report_sha)
    if (type(q_values) is not list or q_values != ["0.25"]
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                   for x in (theta_mae, mean_mae)) or theta_mae <= mean_mae):
        raise ValueError("R1B_QUESTION_NOT_APPLICABLE")
    return t.seal({"schema": "janus.dormammu.r1b.inquiry.v1",
        "report_sha256": report_sha, "question_id": "MOCK_FEATURE_COLLAPSE",
        "question": "Did the observed small-gradient fraction vary within the same q bin, or was it constant?",
        "competing_explanations": ["RAW_FEATURE_CONSTANT", "QUANTIZATION_COLLAPSE", "MISSING_EVIDENCE"],
        "required_evidence": "R1A per-step observed small_fraction, explicit missingness and q values",
        "method": "BOUNDED_EXTERNAL_ENGINEERING_RULE_NOT_LEARNED_AKINATOR",
        "authority_delta": 0, "training_authority": False})


def resolve(question, report):
    if (not t.verified(question) or question.get("schema") != "janus.dormammu.r1b.inquiry.v1"
            or question.get("question_id") != "MOCK_FEATURE_COLLAPSE"
            or not t.verified(report) or report.get("schema") != "janus.dormammu.ramanujan.r1a.replay.v1"
            or report["sha256"] != question.get("report_sha256")
            or report["sha256"] != REPORT_SHA
            or report.get("training_authority") is not False
            or report.get("promotion_authority") is not False):
        raise ValueError("R1B_EVIDENCE_BINDING")
    rows = report["rows"]
    if not 2 <= len(rows) <= 512 or len(rows) != report["steps"]:
        raise ValueError("R1B_COVERAGE")
    values, bins, missing = [], set(), 0
    for i, row in enumerate(rows, 1):
        if row.get("ordinal") != i:
            raise ValueError("R1B_ORDINAL")
        t.sha(row["preclip_sha256"])
        x = row["small_fraction"]
        q = row["mock"]["q"]
        if x is None:
            if q is not None:
                raise ValueError("R1B_MISSINGNESS")
            missing += 1
            continue
        if type(x) not in (float, int) or not math.isfinite(x) or not 0 <= x <= 1 or q != "0.25":
            raise ValueError("R1B_VALUE")
        values.append(float(x))
        bins.add(q)
    unique = len(set(values))
    status = ("UNKNOWN_INCOMPLETE" if missing or len(values) < 2 else
              "QUANTIZATION_COLLAPSE_OBSERVED" if unique > 1 else "RAW_FEATURE_CONSTANT_OBSERVED")
    return t.seal({"schema": "janus.dormammu.r1b.answer.v1",
        "question_sha256": question["sha256"], "report_sha256": report["sha256"],
        "status": status, "observed": len(values), "missing": missing,
        "distinct_raw_values": unique, "distinct_q_values": len(bins),
        "raw_min": min(values) if values else None, "raw_max": max(values) if values else None,
        "causal_claim": False, "training_authority": False, "promotion_authority": False,
        "authority_delta": 0, "gs_delta": 0})
