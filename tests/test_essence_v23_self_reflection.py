"""Evidence-bound ESSENCE self-reflection regression tests."""
import unittest
from tools.essence_v23_continuous_pulse import reflect


class ReflectionTests(unittest.TestCase):
    def test_hold_is_local_and_preserves_failure(self):
        result = reflect([
            {"lane": "a", "status": "HOLD_WORKER_RETRY_BACKOFF",
             "source_sha": "a" * 40, "last_workflow_run": 42},
            {"lane": "b", "status": "DISPATCH_REQUESTED_NOT_WORKER_PASS"},
        ])
        self.assertFalse(result["hold_is_global_stop"])
        self.assertFalse(result["candidate_admitted"])
        self.assertFalse(result["code_change_authorized"])
        self.assertFalse(result["model_promotion_authorized"])
        self.assertEqual(result["findings"][0]["next_research_action"],
                         "REVIEW_PREVIOUS_FAILURE")
        self.assertEqual(result["findings"][0]["last_workflow_run"], 42)
        self.assertEqual(result["findings"][1]["next_research_action"],
                         "AWAIT_WORKER_RECEIPT")
        self.assertTrue(all(x["hypothesis_only"] for x in result["findings"]))

    def test_unknown_status_never_promotes(self):
        result = reflect([{"lane": "x", "status": "UNKNOWN"}])
        self.assertEqual(result["findings"][0]["next_research_action"],
                         "REVIEW_LANE_RECEIPT")
        self.assertFalse(result["model_promotion_authorized"])


if __name__ == "__main__":
    unittest.main()
