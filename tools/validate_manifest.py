"""Validate JANUS v1.1 manifests; stdlib-only, fail closed.

Usage: python -m tools.validate_manifest experiment.json
PENDING is a schema/preflight state, not proof of an exam seal or training.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "protocols" / "HEREDITARY_LEARNING_v1.1.md"
SCHEMA = ROOT / "protocols" / "schema" / "manifest.schema.json"
SHA = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")


def decision_region(lo, hi, delta):
    if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float))
            and isinstance(delta, (int, float)) and 0 < delta and lo <= hi):
        raise ValueError("invalid confidence interval or effect threshold")
    if lo > delta:
        return "PASS"
    if hi < 0:
        return "FAIL"
    if lo > -delta and hi < delta:
        return "NO_BENEFIT"
    return "INCONCLUSIVE"


def validate(manifest, protocol_path=PROTOCOL):
    errors = []
    def check(condition, message):
        if not condition:
            errors.append(message)
    def obj(value, name):
        if not isinstance(value, dict):
            errors.append(name + " must be an object")
            return {}
        return value
    def keys(value, required, allowed, name):
        check(set(required) <= set(value), name + " missing required fields")
        check(set(value) <= set(allowed), name + " unknown fields")
    top = obj(manifest, "manifest")
    required = ("experiment", "lineage", "environment", "datasets",
                "comparisons", "budget", "statistics", "status")
    keys(top, required, required, "manifest")
    experiment = obj(top.get("experiment"), "experiment")
    keys(experiment, ("experiment_id", "protocol_version", "protocol_sha256", "commit_sha"),
         ("experiment_id", "protocol_version", "protocol_sha256", "commit_sha", "amends"), "experiment")
    check(experiment.get("protocol_version") == "1.1", "protocol_version mismatch")
    check(isinstance(experiment.get("experiment_id"), str) and bool(experiment.get("experiment_id")),
          "experiment_id required")
    check(isinstance(experiment.get("commit_sha"), str) and bool(COMMIT.fullmatch(experiment.get("commit_sha", ""))),
          "commit_sha invalid")
    expected = hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest()
    check(experiment.get("protocol_sha256") == expected, "protocol_sha256 mismatch")

    lineage = obj(top.get("lineage"), "lineage")
    lineage_hashes = ("parent_weights_sha256", "parent_rng_state_sha256",
                      "parent_optimizer_state_sha256", "operation_manifest_sha256", "chain_sha256")
    keys(lineage, ("parent", *lineage_hashes), ("parent", *lineage_hashes), "lineage")
    check(lineage.get("parent") == "G66", "parent must be G66")
    for field in lineage_hashes:
        check(isinstance(lineage.get(field), str) and bool(SHA.fullmatch(lineage.get(field, ""))),
              "lineage." + field + " invalid")

    env = obj(top.get("environment"), "environment")
    env_required = ("python_version", "torch_version", "device", "use_deterministic_algorithms",
                    "dependency_lock_sha256")
    keys(env, env_required, (*env_required, "cuda_version", "cudnn_version", "cudnn_deterministic"), "environment")
    check(env.get("device") in ("cpu", "cuda:0", "cuda:1"), "unsupported device")
    check(isinstance(env.get("use_deterministic_algorithms"), bool), "determinism flag invalid")
    check(isinstance(env.get("dependency_lock_sha256"), str)
          and bool(SHA.fullmatch(env.get("dependency_lock_sha256", ""))), "dependency lock SHA invalid")
    for field in ("python_version", "torch_version"):
        check(isinstance(env.get(field), str) and bool(env.get(field)), field + " missing")

    datasets = obj(top.get("datasets"), "datasets")
    keys(datasets, ("proxy", "exam", "isolation"), ("proxy", "exam", "isolation"), "datasets")
    proxy = obj(datasets.get("proxy"), "proxy")
    keys(proxy, ("manifest_sha256", "example_hash_set_sha256", "sources"),
         ("manifest_sha256", "example_hash_set_sha256", "sources", "generator", "generator_seeds"), "proxy")
    exam = obj(datasets.get("exam"), "exam")
    keys(exam, ("manifest_sha256", "example_hash_set_sha256", "sealed_at",
                "seal_commit_sha", "sources", "transformations_from_exam_to_proxy"),
         ("manifest_sha256", "example_hash_set_sha256", "sealed_at", "seal_commit_sha",
          "sources", "transformations_from_exam_to_proxy", "transform_justification"), "exam")
    for name, data in (("proxy", proxy), ("exam", exam)):
        for field in ("manifest_sha256", "example_hash_set_sha256"):
            check(isinstance(data.get(field), str) and bool(SHA.fullmatch(data.get(field, ""))),
                  name + "." + field + " invalid")
        check(isinstance(data.get("sources"), list) and all(isinstance(x, str) for x in data.get("sources", [])),
              name + " sources invalid")
    check(isinstance(exam.get("sealed_at"), str) and bool(exam.get("sealed_at")), "sealed_at missing")
    check(isinstance(exam.get("seal_commit_sha"), str)
          and bool(COMMIT.fullmatch(exam.get("seal_commit_sha", ""))), "seal_commit_sha missing or invalid")
    transforms = exam.get("transformations_from_exam_to_proxy")
    check(isinstance(transforms, list), "transformations invalid")
    if transforms:
        check(bool(exam.get("transform_justification")), "transform justification required")
        errors.append("nonempty exam-to-proxy transformations require independent review: HOLD")
    isolation = obj(datasets.get("isolation"), "isolation")
    keys(isolation, ("intersection_count", "intersection_verified_at", "method", "sources_intersection"),
         ("intersection_count", "intersection_verified_at", "method", "sources_intersection"), "isolation")
    check(type(isolation.get("intersection_count")) is int and isolation.get("intersection_count") == 0,
          "example overlap or unverified intersection")
    check(isolation.get("sources_intersection") == [], "source overlap")
    check(bool(isolation.get("intersection_verified_at")), "intersection verification missing")
    check(bool(isolation.get("method")), "intersection method missing")
    if isinstance(proxy.get("sources"), list) and isinstance(exam.get("sources"), list):
        check(not (set(proxy["sources"]) & set(exam["sources"])), "undeclared source overlap")

    comparisons = top.get("comparisons")
    check(isinstance(comparisons, list) and len(comparisons) == 2, "two comparisons required")
    if not isinstance(comparisons, list):
        comparisons = []
    allowed_comp = ("id", "mechanism", "control", "rng_contract", "parent_filter",
                    "ledger_state_sha256", "ledger_entries_for_parent_count", "swarm_state_sha256")
    ids = []
    for comp in comparisons:
        comp = obj(comp, "comparison")
        keys(comp, ("id", "mechanism", "control", "rng_contract"), allowed_comp, "comparison")
        ids.append(comp.get("id"))
        check(comp.get("rng_contract") in ("no_rng_consumption_on_read", "identical_state_before_ask"),
              "rng contract invalid")
    check(set(ids) == {"auto_evolution", "swarm_optimizer"} and len(ids) == 2, "comparison ids invalid")

    budget = obj(top.get("budget"), "budget")
    keys(budget, ("training_steps_per_branch", "tell_calls_per_branch", "wall_clock_hours", "enforced"),
         ("training_steps_per_branch", "tell_calls_per_branch", "wall_clock_hours", "enforced"), "budget")
    check(budget.get("enforced") is True, "budget must be enforced")
    for field in ("training_steps_per_branch", "tell_calls_per_branch"):
        check(type(budget.get(field)) is int and budget.get(field) >= 0, field + " invalid")
    check(type(budget.get("wall_clock_hours")) in (int, float)
          and budget.get("wall_clock_hours") > 0, "wall clock budget invalid")

    stats = obj(top.get("statistics"), "statistics")
    stats_required = ("min_seeds", "seeds", "test", "alpha", "multiple_comparisons",
                      "family_size", "on_invalid_comparison", "min_effect_size",
                      "direction", "power_sufficiency_criterion")
    keys(stats, stats_required, (*stats_required, "zero_diff_rule", "ci_method", "ci_confidence_level"), "statistics")
    check(stats.get("family_size") == len(comparisons) == 2, "family_size mismatch")
    check(stats.get("multiple_comparisons") == "holm", "Holm required")
    check(stats.get("on_invalid_comparison") == "non_rejected_conservative", "invalid alpha handling")
    check(stats.get("test") == "wilcoxon_signed_rank", "test mismatch")
    check(stats.get("direction") == "score_memory > score_control", "direction mismatch")
    check(type(stats.get("alpha")) in (float, int) and 0 < stats.get("alpha") < 1, "alpha invalid")
    check(type(stats.get("min_seeds")) is int and stats.get("min_seeds") > 0, "min_seeds invalid")
    seeds = stats.get("seeds")
    check(isinstance(seeds, list) and all(type(x) is int for x in seeds)
          and len(seeds) == len(set(seeds)) and len(seeds) >= stats.get("min_seeds", 999999),
          "seeds insufficient or duplicated")
    effect = obj(stats.get("min_effect_size"), "min_effect_size")
    keys(effect, ("value", "basis", "pilot_data_sha256"),
         ("value", "basis", "pilot_data_sha256"), "min_effect_size")
    check(type(effect.get("value")) in (float, int) and effect.get("value") > 0, "min_effect_size invalid")
    check(bool(effect.get("basis")), "effect basis missing")
    check(isinstance(effect.get("pilot_data_sha256"), str)
          and bool(SHA.fullmatch(effect.get("pilot_data_sha256", ""))), "pilot hash invalid")
    check(top.get("status") in ("PENDING", "PASS", "FAIL", "NO_BENEFIT", "INCONCLUSIVE", "INVALID"),
          "status invalid")
    return errors


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m tools.validate_manifest path/to/manifest.json", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        errors = validate(manifest)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors = [str(exc)]
    if errors:
        print("INVALID: " + "; ".join(errors), file=sys.stderr)
        return 1
    print("VALID_SCHEMA_ONLY: no proof of isolation, seal or experiment execution")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
