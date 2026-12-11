"""Four scientific gates for the existing CONDUCTOR (read-only intake).

Source-bound historical reports are not independent attestation. This adapter
does not dispatch jobs, train, modify weights, or grant promotion authority.
"""
from __future__ import annotations
import math
from datetime import datetime, timezone
from tools.conductor_organism_observation import gh_read
from tools.conductor_organic_synchronization_r27 import pinned_head, pinned_file

REG = "Hawkar-usls/janus-meta-registry"
GEN = "Hawkar-usls/Janus_Genesis"
SOURCES = {
    "unity": (REG, "data/JANUS_INTELLECTUAL_UNITY_PRIORITY_DECISION_2026-12-08.json", "janus.development.priority.decision.v1"),
    "ego": (REG, "data/JANUS_INTELLECTUAL_UNITY_R1D_EGO_EVIDENCE_GATE_2026-12-09.json", "janus.ego.unity.r1d.evidence_gate.v1"),
    "score": (REG, "data/JANUS-GEAR-SCORE-R35-COGNITIVE-HOMEOSTASIS-RESULT.json", None),
    "river": (REG, "data/MAAT_R14G_RIVER_EXPERIENCE_DRIVEN_PLASTICITY.json", "janus.maat.r14g.river_integration_review.v1"),
    "custody": (GEN, "research/nimb_neural_population/river-r12a/48758456542/manifest.json", "janus.nimb.river.research_custody.v1"),
    "akinator": (REG, "data/JANUS_AKINATOR_ADAPTIVE_CURIOSITY_R15B_FULL_REGISTRY_EXAM_RESULT_2026-12-08.json", "janus.akinator.adaptive_curiosity.full_registry_exam.result.r15b"),
    "graf": (REG, "JANUS-GRAF-PROTECTED-NEURAL-ASSIMILATION-R1-2026-12-10-v1.0.json", "janus.graf.protected_neural_assimilation.preregistration.v1"),
}

def finite(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("NONFINITE_METRIC")
    return x

def read_sources(read):
    heads, data, refs = {}, {}, {}
    for name, (repo, path, schema) in SOURCES.items():
        refs[name] = {"repository": repo, "path": path, "status": "UNKNOWN"}
        try:
            if repo not in heads:
                heads[repo] = pinned_head(read, repo, "main")
            doc, digest = pinned_file(read, repo, path, heads[repo])
            if schema is not None and doc.get("schema") != schema:
                raise ValueError("SCHEMA_MISMATCH")
            if name == "score" and doc.get("id") != "JANUS-GEAR-SCORE-R35-COGNITIVE-HOMEOSTASIS-RESULT":
                raise ValueError("IDENTITY_MISMATCH")
            refs[name].update(status="PINNED_REPORT_READ", commit=heads[repo], sha256=digest)
            data[name] = doc
        except (ValueError, TypeError, KeyError, AttributeError, OSError):
            continue
    return data, refs

def evaluate(data):
    result = {
        "collective": {
            "organs": ["KENSHI", "SPAWNCH", "GENESIS"],
            "sources": ["unity"],
            "status": "HOLD_MATCHED_POPULATION_EXAM_REQUIRED",
            "next_exam": {"arms": ["independent", "shared_blackboard", "shuffled_handoff"],
                "controls": ["same_real_unseen_task_ids", "same_parent_weights", "same_population", "same_total_cpu_and_token_budget", "same_tool_access", "include_communication_cost", "freeze_scoring_before_outcomes"],
                "measure": ["paired_task_success", "paired_cost", "causal_handoff", "identity_retention"],
                "admit_only": "Positive paired gain over independent and shuffled handoff at matched total resources; blinded verifier and cold replay."},
        },
        "reward_integrity": {
            "organs": ["MAAT", "EGO", "SNAP!"],
            "sources": ["score", "ego", "river"],
            "status": "HOLD_INDEPENDENT_CRITIC_AND_ITEMWISE_RETENTION_REQUIRED",
            "next_exam": {"controls": ["precommit_target_and_verifier", "itemwise_old_skill_retention", "unseen_real_tasks", "independent_critic", "reject_metric_only_gain"],
                          "admit_only": "No protected skill lost; positive held-out gain; independent EGO/SNAP receipt bound to exact candidate."},
        },
        "hereditary_plasticity": {
            "organs": ["AUTODIDACT", "NIMB", "TACHYON"],
            "sources": ["river", "custody"],
            "status": "HOLD_COLD_RESTORE_AND_CAUSAL_GAIN_REQUIRED",
            "next_exam": {"arms": ["parent_reset", "inherited_experience", "matched_nonmemory_policy"],
                          "controls": ["real_frozen_split", "same_parent_and_batch_order", "same_optimizer_steps_and_budget", "cold_worker_exact_tensor_digest", "protected_skill_replay", "preserve_rejected_lineage"],
                          "admit_only": "Three causally linked generations, itemwise retention and positive matched experience-specific gain on untouched real holdout."},
        },
        "epistemic_intelligence": {
            "organs": ["AKINATOR", "HRAiN", "GRAF", "FUNDAMENTUM"],
            "sources": ["akinator", "graf"],
            "status": "HOLD_REAL_ACQUISITION_UTILITY_AND_CALIBRATION_REQUIRED",
            "next_exam": {"arms": ["no_acquisition", "fixed_retrieval", "adaptive_acquisition", "matched_random_source"],
                          "controls": ["real_unseen_task", "same_parent", "freeze_query_and_expected_utility", "verify_source_provenance", "charge_retrieval_cost", "no_holdout_leakage"],
                          "measure": ["net_verified_gain", "risk_coverage", "brier_score", "cost", "protected_retention"],
                          "admit_only": "Positive acquisition-specific gain, calibrated abstention, verified evidence, no regression."},
        },
    }
    def measure(key, fn):
        try:
            result[key]["historical_observation"] = fn()
        except (KeyError, TypeError, ValueError, AttributeError):
            result[key]["historical_observation"] = None
        result[key]["evidence_complete"] = all(s in data for s in result[key]["sources"])
        result[key]["promotion"] = False
        result[key]["gs_delta"] = 0
    def unity():
        x = data["unity"]["evidence"][0]
        return {"run": x["run"], "joint_question": x["adaptive_joint"]["question"],
                "joint_answer": x["adaptive_joint"]["answer"],
                "matched_population_gain": None, "scope": x["scope"]}
    def reward():
        x = data["score"]["actual"]
        losses = x["retention_losses"]
        critic = data["ego"]
        maat = data["river"]["maat"]
        return {"copy_protected_losses": len(losses["r35_copy"]),
                "semantic_protected_losses": len(losses["r35_semantic"]),
                "critic_independent_reported": critic["independent_ego"],
                "maat_training_status": maat["training_status"],
                "candidate_admission": False}
    def heredity():
        g2 = data["river"]["river"]["g2"]
        c = data["custody"]
        return {"inherited_minus_reset_nll": finite(g2["inherited_nll"]) - finite(g2["reset_nll"]),
                "inherited_minus_reset_accuracy": finite(g2["inherited_accuracy"]) - finite(g2["reset_accuracy"]),
                "g3_executed_reported": data["river"]["river"]["g3_executed"],
                "custody_status": c["status"], "tensor_sha256": c["tensor_sha256"],
                "optimizer_rng_resume_reported": c["optimizer_rng_resume"],
                "production_promotion_reported": c["production_promotion"]}
    def epistemic():
        a = data["akinator"]["results"]["adaptive"]["result"]
        checks = a["checks"]
        if not checks or any(type(v) is not bool for v in checks.values()):
            raise ValueError("INVALID_CHECKS")
        g = data["graf"]["prior_negative_control"]
        return {"akinator_status": a["status"], "checks_passed": sum(checks.values()), "checks_total": len(checks),
                "failed_checks": sorted(k for k,v in checks.items() if not v),
                "graf_knowledge_minus_control_nll": finite(g["full_knowledge_nll"]) - finite(g["full_control_nll"]),
                "graf_knowledge_minus_parent_anchor_nll": finite(g["anchor_knowledge"]) - finite(g["anchor_parent"])}
    for k, f in (("collective", unity), ("reward_integrity", reward), ("hereditary_plasticity", heredity), ("epistemic_intelligence", epistemic)):
        measure(k, f)
    return result

def collect_four_gates(read=gh_read):
    data, refs = read_sources(read)
    return {"schema": "janus.conductor.four_scientific_gates.r1",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "scope": "PINNED_HISTORICAL_REPORT_INTAKE_NOT_NEW_TRAINING_OR_INDEPENDENT_ATTESTATION",
            "sources": refs, "gates": evaluate(data),
            "native_training": False, "dispatch_count": 0, "paid_api_calls": 0,
            "promotion": False, "gs_delta": 0, "authority_delta": 0}
