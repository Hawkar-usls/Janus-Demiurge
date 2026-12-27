"""Contract tests only: no synthetic training or exam evidence."""
import copy
import hashlib
import unittest

from tools.validate_manifest import PROTOCOL, decision_region, validate

H = "a" * 64
C = "b" * 40


def sample():
    return {
        "experiment": {"experiment_id": "contract-test-only", "protocol_version": "1.1",
                       "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                       "commit_sha": C},
        "lineage": {"parent": "G66", **{k: H for k in
                    ("parent_weights_sha256", "parent_rng_state_sha256",
                     "parent_optimizer_state_sha256", "operation_manifest_sha256", "chain_sha256")}},
        "environment": {"python_version": "3.11", "torch_version": "2.3",
                        "device": "cpu", "use_deterministic_algorithms": True,
                        "dependency_lock_sha256": H},
        "datasets": {
            "proxy": {"manifest_sha256": H, "example_hash_set_sha256": H,
                      "sources": ["proxy-only"]},
            "exam": {"manifest_sha256": H, "example_hash_set_sha256": H,
                     "sealed_at": "2026-12-22T00:00:00Z", "seal_commit_sha": C,
                     "sources": ["exam-only"], "transformations_from_exam_to_proxy": []},
            "isolation": {"intersection_count": 0, "intersection_verified_at": "test-only",
                          "method": "test-only", "sources_intersection": []}
        },
        "comparisons": [
            {"id": "auto_evolution", "mechanism": "spiral_ledger_feedback",
             "control": "empty_ledger", "rng_contract": "no_rng_consumption_on_read"},
            {"id": "swarm_optimizer", "mechanism": "pbest_gbest_memory",
             "control": "cold_start", "rng_contract": "identical_state_before_ask"}],
        "budget": {"training_steps_per_branch": 1000, "tell_calls_per_branch": 100,
                   "wall_clock_hours": 48, "enforced": True},
        "statistics": {"min_seeds": 10, "seeds": list(range(1, 11)),
                       "test": "wilcoxon_signed_rank", "alpha": 0.05,
                       "multiple_comparisons": "holm", "family_size": 2,
                       "on_invalid_comparison": "non_rejected_conservative",
                       "min_effect_size": {"value": 0.05, "basis": "pilot",
                                           "pilot_data_sha256": H},
                       "direction": "score_memory > score_control",
                       "power_sufficiency_criterion": "ci_half_width < min_effect_size"},
        "status": "PENDING"
    }


class DecisionRegions(unittest.TestCase):
    def test_regions(self):
        cases = [
            ((0.06, 0.10), "PASS"),
            ((-0.02, 0.03), "NO_BENEFIT"),
            ((-0.05, 0.01), "INCONCLUSIVE"),
            ((-0.10, -0.06), "FAIL"),
            ((0.04, 0.08), "INCONCLUSIVE"),
            ((-0.06, 0.08), "INCONCLUSIVE"),
            ((0.051, 0.052), "PASS"),
            ((-0.049, 0.049), "NO_BENEFIT")
        ]
        for (lo, hi), expected in cases:
            with self.subTest(lo=lo, hi=hi):
                self.assertEqual(decision_region(lo, hi, 0.05), expected)


class ManifestValidator(unittest.TestCase):
    def test_structural_example_is_not_a_seal(self):
        self.assertEqual(validate(sample()), [])

    def test_negative_cases(self):
        changes = [
            lambda m: m["datasets"]["isolation"].update(intersection_count=1),
            lambda m: m["datasets"]["exam"].pop("seal_commit_sha"),
            lambda m: m["statistics"].update(family_size=1),
            lambda m: m["experiment"].update(protocol_sha256=H),
            lambda m: m["datasets"]["isolation"].update(sources_intersection=["shared"]),
            lambda m: m["datasets"]["proxy"].update(sources=["exam-only"]),
            lambda m: m["budget"].update(enforced=False),
            lambda m: m["datasets"]["exam"].update(transformations_from_exam_to_proxy=["crop"]),
            lambda m: m.update(unregistered_field="bad"),
        ]
        for change in changes:
            m = copy.deepcopy(sample())
            change(m)
            with self.subTest(change=change):
                self.assertTrue(validate(m))


if __name__ == "__main__":
    unittest.main()
