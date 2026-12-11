"""Four scientific gates for the existing CONDUCTOR (read-only intake).

Source-bound historical reports are not independent attestation. This adapter
does not dispatch jobs, train, modify weights, or grant promotion authority.
"""
from __future__ import annotations
import math
import time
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
                started = time.monotonic_ns()
                heads[repo] = pinned_head(read, repo, "main")
                refs[name]["shared_head_lookup_ns"] = time.monotonic_ns() - started
            started = time.monotonic_ns()
            doc, digest = pinned_file(read, repo, path, heads[repo])
            refs[name]["file_read_and_verify_ns"] = time.monotonic_ns() - started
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


def utility_diversity_r18(data, refs):
    """Bounded paired reuse of real, already verified gate inputs.
    Controlled demand, not observed production demand or independent SNAP.
    No extra network reads, no skipped source checks, no training authority.
    """
    import hashlib, json, time
    from statistics import median
    from tools.beacon_external_receiver import seal
    from tools.conductor_resource_economy_r36b6 import timed
    from janus_model.extensions.tachyon_memory_value import epistemic_value_status_r19

    # Disjoint source sets in the existing gate evaluator. All source bytes
    # have already been acquired and verified by read_sources().
    cohorts = (("collective", ("unity",)),
               ("epistemic_intelligence", ("akinator", "graf")),
               ("hereditary_plasticity", ("river", "custody")))
    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode()
    rows = []
    for gate, names in cohorts:
        try:
            if not all(k in data and refs[k]["status"] == "PINNED_REPORT_READ" for k in names):
                raise ValueError("R18_SOURCE_UNKNOWN")
            inputs = encode({k:data[k] for k in names})
            if not 0 < len(inputs) <= 262144:
                raise ValueError("R18_INPUT_BOUND")
            sources = {k:refs[k]["sha256"] for k in names}
            group = hashlib.sha256(encode({"gate":gate,"sources":sources})).hexdigest()
            def compute():
                return encode(evaluate(json.loads(inputs))[gate])
            expected=compute()
            if json.loads(expected)["historical_observation"] is None:
                raise ValueError("R18_OBSERVATION_UNKNOWN")
            if not 0 < len(expected) <= 65536:
                raise ValueError("R18_RESULT_BOUND")
            def prepare():
                result=compute()
                return result, hashlib.sha256(result).digest()
            def reuse(memory):
                raw,digest=memory
                if hashlib.sha256(raw).digest()!=digest:
                    raise ValueError("R18_MEMORY_DIGEST")
                # Produce identical canonical output for both arms.
                return raw
            memory,setup=timed(prepare)
            if reuse(memory)!=expected:
                raise ValueError("R18_CAL_PARITY")
            cold=[timed(compute)[1]["wall_ns"] for _ in range(5)]
            warm=[timed(lambda:reuse(memory))[1]["wall_ns"] for _ in range(5)]
            cal={"compute_ns":int(median(cold)), "reuse_ns":int(median(warm)),
                 "setup_ns":setup["wall_ns"]}
            plans=[]
            for n in (1,16):
                a=n*cal["compute_ns"]; b=cal["setup_ns"]+n*cal["reuse_ns"]
                plans.append({"demand":n,"predicted_compute_ns":a,
                    "predicted_reuse_ns":b,"baseline_choice":"reuse" if b<a else "compute"})
            frozen=seal({"schema":"janus.tachyon.utility.r18.plan.v1","group":group,
                "gate":gate,"source_digests":sources,"input_bytes":len(inputs),
                "calibration":cal,"plans":plans,"scope":"LOCAL_CONTROLLED_REUSE_ALREADY_ACQUIRED_INPUT",
                "authority_delta":0,"training_admission":False})
            print("ETERNAL_IMMUNITY_R18_FROZEN",json.dumps(frozen,sort_keys=True),flush=True)
            costs_read=[refs[k].get("file_read_and_verify_ns") for k in names]
            source_read_ns=sum(costs_read) if all(type(v) is int and v>=0 for v in costs_read) else None
            typed_features=[epistemic_value_status_r19(frozen,p["demand"],source_read_ns) for p in plans]
            print("ETERNAL_IMMUNITY_R19_FEATURES",json.dumps(typed_features,sort_keys=True),flush=True)
            observations=[]
            for index,p in enumerate(plans):
                n=p["demand"]
                costs={}
                def control():
                    return [compute() for _ in range(n)]
                def retained():
                    entry=prepare()
                    return [reuse(entry) for _ in range(n)]
                for arm in (("compute","reuse") if index%2==0 else ("reuse","compute")):
                    out,metric=timed(control if arm=="compute" else retained)
                    if len(out)!=n or any(x!=expected for x in out):
                        raise ValueError("R18_OUTPUT_PARITY")
                    costs[arm]=metric
                a,b=costs["compute"]["wall_ns"],costs["reuse"]["wall_ns"]
                observations.append({"demand":n,"cost":costs,"delta_wall_ns":a-b,
                    "baseline_choice":p["baseline_choice"],"observed_best":"reuse" if b<a else "compute",
                    "output_sha256":hashlib.sha256(expected).hexdigest(),"output_parity":True})
            rows.append(seal({"group":group,"gate":gate,"plan":frozen,
                "observations":observations,"epistemic_features_r19":typed_features,
                "common_source_read_and_verify_ns":source_read_ns,
                "full_acquisition_counterfactual_ns":None,"status":"LOCAL_PAIRED_COST_CANDIDATE",
                "independent_exam":False,"training_admission":False}))
        except (ValueError,KeyError,TypeError,OSError,AttributeError,OverflowError):
            rows.append({"gate":gate,"status":"HOLD_SOURCE_OR_PAIR_INVALID","training_admission":False})
    groups=[r for r in rows if r["status"]=="LOCAL_PAIRED_COST_CANDIDATE"]
    return seal({"schema":"janus.tachyon.utility.r18.cohort.v1",
        "status":"LOCAL_COHORT_MEASURED" if groups else "HOLD_NO_PAIRS",
        "groups":rows,"distinct_task_groups":len(groups),
        "paired_observations":sum(len(r["observations"]) for r in groups),
        "eligible_training_rows":0,"legacy_tachyon_min_samples":50,
        "neural_prediction":None,"neural_status":"ABSTAIN_NO_ADMITTED_CAUSAL_LABELS",
        "production_demand_observed":False,"independent_ego_snap":False,"nimb_ack":None,
        "training_admission":False,"authority_delta":0,"gs_delta":0,
        "scope":"REAL_SOURCE_DOCUMENTS_CONTROLLED_LOCAL_REPEATED_DEMAND_NO_NETWORK_COST_CLAIM"})

def collect_four_gates(read=gh_read):
    data, refs = read_sources(read)
    from janus_model.extensions.tachyon_memory_value import local_profitability_ceiling_r23, profitability_r23
    cohort = utility_diversity_r18(data, refs)
    ceiling = local_profitability_ceiling_r23(cohort)
    print("ETERNAL_IMMUNITY_R23_CEILING", __import__("json").dumps(ceiling,sort_keys=True),flush=True)
    return {"schema": "janus.conductor.four_scientific_gates.r1",
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "scope": "PINNED_HISTORICAL_REPORT_INTAKE_NOT_NEW_TRAINING_OR_INDEPENDENT_ATTESTATION",
            "sources": refs, "gates": evaluate(data),
            "utility_diversity_r18": cohort,
            "profitability_ceiling_r23": ceiling,
            "neural_profitability_r23": profitability_r23(None),
            "acquisition_accounting_r19": {"shared_head_lookup_ns":sum(r.get("shared_head_lookup_ns",0) for r in refs.values()),
                "observed_file_read_and_verify_ns":sum(r.get("file_read_and_verify_ns",0) for r in refs.values()),
                "verified_sources":sum(r["status"]=="PINNED_REPORT_READ" for r in refs.values()),
                "scope":"SUCCESSFUL_OBSERVED_SHARED_SOURCE_COSTS_ONLY",
                "full_counterfactual_utility_ns":None,"training_admission":False},
            "native_training": False, "dispatch_count": 0, "paid_api_calls": 0,
            "promotion": False, "gs_delta": 0, "authority_delta": 0}


def independent_runner_r20(observation, read=gh_read):
    """Second-runner replay and actual full-read cost pair on pinned real inputs.
    Same implementation and GitHub failure domain; not independent EGO/SNAP.
    No production route changes, no model fit, and no new permissions.
    """
    import hashlib
    import json
    import os
    import re
    from tools.beacon_external_receiver import check, seal
    from tools.conductor_resource_economy_r36b6 import timed

    gates = observation["four_scientific_gates_r1"]
    refs = gates["sources"]
    cohort = gates["utility_diversity_r18"]
    check(cohort)
    expected_groups = {"collective": ("unity",),
                       "epistemic_intelligence": ("akinator", "graf"),
                       "hereditary_plasticity": ("river", "custody")}
    def encode(x):
        return json.dumps(x, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode()
    rows = []
    for item in cohort["groups"][:3]:
        gate = item["gate"]
        try:
            if gate not in expected_groups or item["status"] != "LOCAL_PAIRED_COST_CANDIDATE":
                raise ValueError("R20_NO_CANDIDATE")
            check(item)
            plan = item["plan"]
            check(plan)
            names = expected_groups[gate]
            if set(plan["source_digests"]) != set(names) or plan["gate"] != gate:
                raise ValueError("R20_SOURCE_SET")
            expected = set()
            for row in item["observations"]:
                if (row["output_parity"] is not True or row["delta_wall_ns"] !=
                        row["cost"]["compute"]["wall_ns"] - row["cost"]["reuse"]["wall_ns"]):
                    raise ValueError("R20_ARITHMETIC")
                expected.add(row["output_sha256"])
            if len(expected)!=1 or len(item["observations"])!=2:
                raise ValueError("R20_OUTPUT_IDENTITY")
            digest = next(iter(expected))
            if not re.fullmatch(r"[a-f0-9]{64}",digest):
                raise ValueError("R20_DIGEST")
            for k in names:
                repo,path,schema=SOURCES[k]
                r=refs[k]
                if (r["repository"]!=repo or r["path"]!=path
                        or r["sha256"]!=plan["source_digests"][k]
                        or not re.fullmatch(r"[a-f0-9]{40}",r["commit"])):
                    raise ValueError("R20_PIN")
            def retrieve():
                inputs={}
                for k in names:
                    repo,path,schema=SOURCES[k]
                    doc,h=pinned_file(read,repo,path,refs[k]["commit"])
                    if h!=plan["source_digests"][k] or doc.get("schema")!=schema:
                        raise ValueError("R20_PIN_REPLAY")
                    inputs[k]=doc
                raw=encode(inputs)
                if len(raw)!=plan["input_bytes"]:
                    raise ValueError("R20_INPUT_REPLAY")
                result=encode(evaluate(inputs)[gate])
                if hashlib.sha256(result).hexdigest()!=digest:
                    raise ValueError("R20_OUTPUT_REPLAY")
                return result
            # Freeze pair before reads. Both arms read and verify at least once.
            # Reuse is within this fixed two-consumption task only, not a
            # substitute for the live Conductor's required source checks.
            demand=2
            order=("control","reuse") if len(rows)%2==0 else ("reuse","control")
            frozen=seal({"schema":"janus.tachyon.utility.r20.pair_plan.v1",
                "run_id":os.environ.get("GITHUB_RUN_ID"),"head":os.environ.get("GITHUB_SHA"),
                "group":plan["group"],"source_plan_sha256":plan["sha256"],
                "source_digests":plan["source_digests"],"expected_output_sha256":digest,
                "demand":demand,"order":list(order),"max_source_reads":3*len(names),
                "scope":"PINNED_DOCUMENT_READ_AND_VERIFICATION_CONTROLLED_DEMAND",
                "authority_delta":0})
            print("ETERNAL_IMMUNITY_R20_FROZEN",json.dumps(frozen,sort_keys=True),flush=True)
            def control():
                return [retrieve() for _ in range(demand)]
            def reuse():
                value=retrieve()
                return [value for _ in range(demand)
                        if hashlib.sha256(value).hexdigest()==digest]
            costs={}
            for arm in order:
                out,metric=timed(control if arm=="control" else reuse)
                if len(out)!=demand or any(hashlib.sha256(v).hexdigest()!=digest for v in out):
                    raise ValueError("R20_PAIR_PARITY")
                costs[arm]=metric
            rows.append(seal({"schema":"janus.tachyon.utility.r20.pair.v1",
                "group":plan["group"],"gate":gate,"plan":frozen,
                "source_cohort_sha256":cohort["sha256"],"source_group_sha256":item["sha256"],
                "cost":costs,"delta_wall_ns":costs["control"]["wall_ns"]-costs["reuse"]["wall_ns"],
                "source_reads_control":demand*len(names),"source_reads_reuse":len(names),
                "output_parity":True,"source_and_output_replayed":True,
                "status":"SECOND_RUNNER_PAIRED_COST_CANDIDATE",
                "independent_ego_snap":False,"training_admission":False}))
        except (ValueError,KeyError,TypeError,OSError,AttributeError,OverflowError):
            rows.append({"gate":gate,"status":"HOLD_REPLAY_OR_PAIR_INVALID","training_admission":False})
    good=[r for r in rows if r["status"]=="SECOND_RUNNER_PAIRED_COST_CANDIDATE"]
    return seal({"schema":"janus.tachyon.utility.r20.second_runner.v1",
        "run_id":os.environ.get("GITHUB_RUN_ID"),"head":os.environ.get("GITHUB_SHA"),
        "source_cohort_sha256":cohort["sha256"],"rows":rows,"pairs":len(good),
        "status":"SECOND_RUNNER_MEASURED" if good else "HOLD_NO_REPLAY",
        "scope":"SEPARATE_RUNNER_SAME_EVALUATOR_AND_PLATFORM_NOT_INDEPENDENT_EGO",
        "eligible_training_rows":0,"neural_training":False,"nimb_ack":None,
        "training_admission":False,"authority_delta":0,"gs_delta":0})


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path
    if len(sys.argv)!=4 or sys.argv[1]!="--r20-second-runner":
        raise SystemExit("usage: --r20-second-runner OBSERVATION OUTPUT")
    p=Path(sys.argv[2])
    if p.is_symlink() or not p.is_file() or not 0<p.stat().st_size<=2_000_000:
        raise SystemExit("R20_OBSERVATION_BOUND")
    result=independent_runner_r20(json.loads(p.read_bytes()))
    out=Path(sys.argv[3])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("ETERNAL_IMMUNITY_R20_RESULT",json.dumps(result,sort_keys=True),flush=True)
