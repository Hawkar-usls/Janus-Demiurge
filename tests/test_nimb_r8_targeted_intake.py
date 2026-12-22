import unittest
from unittest.mock import patch
from tools import nimb_r8_targeted_intake as t


class TargetedIntakeTests(unittest.TestCase):
    def row(self, head, wf, day="2026-12-21T00:00:00Z", rid=1):
        return {"head":head, "workflow":wf, "created_at":day, "run_id":rid}

    def test_prefer_distinct_heads_over_repetition(self):
        repeated = self.row("a", "preferred")
        distinct = self.row("b", "other")
        self.assertLess(t.priority(distinct, {"a"}, {}, {"preferred"}),
                        t.priority(repeated, {"a"}, {}, {"preferred"}))

    def test_family_breadth_before_repeat(self):
        a, b = self.row("a", "preferred"), self.row("b", "other")
        self.assertLess(t.priority(b, set(), {"preferred":1}, {"preferred"}),
                        t.priority(a, set(), {"preferred":1}, {"preferred"}))

    def test_success_only_family_priority(self):
        a, b = self.row("a", "preferred"), self.row("b", "other")
        self.assertLess(t.priority(a, set(), {}, {"preferred"}),
                        t.priority(b, set(), {}, {"preferred"}))

    def test_existing_combined_read_budget(self):
        self.assertEqual(t.BUDGET, t.i.READ_LIMIT+t.i.SUCCESS_READ_LIMIT+t.i.ARCHIVE_READ_LIMIT)
        self.assertLessEqual(1+t.MAX_PROBES+3*t.MAX_CAPTURE, t.BUDGET)

    def test_legacy_cursor_advances_without_expanding_budget(self):
        p = {"scope":"EXACT_R8_SOURCE_ROUTING_ONLY",
             "probes":[{"workflow":"CANONICAL_WIDE"}, {"workflow":"x"}]}
        cursor = t.previous_probes(p)
        self.assertEqual(t.next_page(cursor, "CANONICAL_WIDE"), 2)
        self.assertEqual(t.next_page(cursor, "new"), 1)
        self.assertLess(t.probe_priority("new", {"new", "x"}, cursor, 9),
                        t.probe_priority("x", {"new", "x"}, cursor, 0))
        cursor["x"]["page"] = t.MAX_PAGE
        self.assertEqual(t.next_page(cursor, "x"), 1)
        cursor["x"]["page"] = 1
        cursor["x"]["has_more"] = False
        self.assertEqual(t.next_page(cursor, "x"), 1)

    def test_non_routing_proof_cannot_seed_cursor(self):
        self.assertEqual(t.previous_probes({"scope":"TRAINING"}), {})

    def test_do_not_discover_after_admitted_plan(self):
        with patch.object(t.i, "r8_discovery_basis", return_value={"plan_exists":True}), \
             patch.object(t.i, "gh_read") as get:
            self.assertIsNone(t.collect({}, {}, "100"))
            get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
