"""Prospective adaptive research ordering contract."""
import unittest
from tools.essence_v23_continuous_pulse import adaptive_research_order


class AdaptiveOrderTests(unittest.TestCase):
    def test_failure_first_stable_and_no_unverified_speedup(self):
        entries = [
            {"lane": "z", "status": "HOLD_NO_NEW_INPUT"},
            {"lane": "b", "status": "HOLD_SOURCE_FETCH_FAILED"},
            {"lane": "a", "status": "HOLD_SOURCE_FETCH_FAILED"},
        ]
        before = [dict(x) for x in entries]
        r = adaptive_research_order(entries)
        self.assertEqual(entries, before)
        self.assertEqual([x["lane"] for x in r["ranked_research"]], ["a", "b", "z"])
        self.assertFalse(r["dispatch_order_modified"])
        self.assertFalse(r["speedup_proven"])
        self.assertEqual(r["learning_updates"], 0)
        self.assertIn("INDEPENDENT_EVALUATION", r["future_optimization_requires"])


if __name__ == "__main__":
    unittest.main()
