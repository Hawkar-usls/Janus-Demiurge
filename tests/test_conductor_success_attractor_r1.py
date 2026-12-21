import unittest

from tools.conductor_success_attractor_r1 import POLICY, build_schedule, summarize_centres


def row(root, feature, target):
    return {"root": root, "feature": feature, "target": target}


class SuccessAttractorCurriculumTests(unittest.TestCase):
    def test_more_successes_than_failures_without_erasing_contrast(self):
        rows = [
            row("run-a", [1, 2, 3, 4], "success"),
            row("run-b", [1, 2, 3, 5], "success"),
            row("run-c", [1, 2, 3, 6], "success"),
            row("run-d", [1, 2, 8, 9], "success"),
            row("run-e", [1, 2, 3, 7], "failure"),
            row("run-f", [20, 21, 22], "failure"),
        ]
        schedule = build_schedule(rows, list(range(2, 26, 2)))
        labels = [entry[2] for entry in schedule]
        self.assertGreater(labels.count("success"), labels.count("failure"))
        self.assertGreater(labels.count("failure"), 0)
        self.assertEqual([entry[0] for entry in schedule], list(range(2, 26, 2)))

    def test_contradictory_feature_is_excluded(self):
        rows = [
            row("run-a", [1, 2, 3], "success"),
            row("run-b", [1, 2, 3], "failure"),
            row("run-c", [8, 9, 10], "success"),
            row("run-d", [8, 9, 11], "failure"),
        ]
        schedule = build_schedule(rows, [1, 2, 3, 4])
        contradictory = __import__("tools.beacon_external_receiver", fromlist=["sha"]).sha([1, 2, 3])
        self.assertNotIn(contradictory, [entry[1] for entry in schedule])
        report = summarize_centres(rows)
        self.assertEqual(report["ambiguous_feature_count"], 1)
        self.assertFalse(report["authority"])

    def test_centre_similarity_preserves_local_order(self):
        rows = [
            row("run-a", [1, 2, 3, 4], "success"),
            row("run-b", [4, 3, 2, 1], "success"),
            row("run-c", [1, 2, 5, 6], "failure"),
        ]
        report = summarize_centres(rows)
        self.assertEqual(report["centre_count"], 2)
        self.assertAlmostEqual(sum(x["attention_share"] for x in report["centres"]), 1.0)
        self.assertTrue(all(x["distinct_source_roots"] >= 1 for x in report["centres"]))

    def test_no_success_centre_holds_instead_of_fabricating(self):
        rows = [row("run-a", [1, 2], "failure"), row("run-b", [3, 4], "failure")]
        with self.assertRaisesRegex(ValueError, "NO_VERIFIED_SUCCESS_CENTRE"):
            build_schedule(rows, [1, 2])

    def test_deterministic_and_no_synthetic_samples(self):
        rows = [
            row("run-a", [1, 2, 3], "success"),
            row("run-b", [1, 2, 4], "success"),
            row("run-c", [1, 2, 5], "failure"),
            row("run-d", [9, 10, 11], "failure"),
        ]
        a = build_schedule(rows, [2, 4, 6, 8])
        b = build_schedule(rows, [2, 4, 6, 8])
        self.assertEqual(a, b)
        self.assertFalse(POLICY["synthetic_examples"])
        self.assertFalse(POLICY["independent_exam"])
        self.assertFalse(POLICY["production_promotion"])


if __name__ == "__main__":
    unittest.main()
