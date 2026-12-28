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


class QueueTests(unittest.TestCase):
    def test_bounded_concurrent_gets_and_local_failure(self):
        from threading import Barrier, current_thread, Lock
        from unittest.mock import patch
        from tools import essence_v23_continuous_pulse as p
        barrier, threads, lock = Barrier(2), set(), Lock()
        def read(lane, token):
            with lock:
                threads.add(current_thread().ident)
            if lane in p.LANES[:2]:
                barrier.wait(timeout=5)
            if lane == p.LANES[0]:
                raise OSError("private")
            return [], []
        with patch.object(p, "fetch_inputs", side_effect=read):
            inputs, failures = p.observe_lanes("placeholder")
        self.assertEqual(len(threads), 2)
        self.assertEqual(list(inputs), [lane.name for lane in p.LANES])
        self.assertEqual(failures, {p.LANES[0].name: "OSError"})

    def test_pinned_history_replay_and_shadow_only(self):
        from datetime import timedelta
        from tests.test_essence_v23_continuous_pulse import NOW, change, workflow
        from tools import essence_v23_continuous_pulse as p
        inputs = {}
        for index, lane in enumerate(p.LANES):
            runs = []
            for i, seconds in enumerate([10, 10, 50, 10]):
                at = NOW - timedelta(minutes=100 - i*15)
                runs.append(dict(workflow(at, rid=100*index+i+1),
                                 head_sha="a"*40, event="workflow_dispatch", run_attempt=1,
                                 path=".github/workflows/" + lane.workflow,
                                 updated_at=(at+timedelta(seconds=seconds+10-index)).isoformat()))
            inputs[lane.name] = ([change(NOW)], runs)
        decisions = p.plan(inputs, now=NOW)
        q = p.shadow_queue(decisions, inputs, NOW)
        self.assertEqual(q["proposed_slots"], [p.LANES[0].name, p.LANES[-1].name])
        self.assertEqual([d["lane"] for d in decisions if d["status"] == "DISPATCH_PLANNED"],
                         q["baseline"][:2])
        trial = q["rows"][0]["replay"][0]
        self.assertEqual((trial["median_abs_error"], trial["last_abs_error"]), (0, 40))
        bad = [dict(runs[0], id=501, updated_at=(NOW+timedelta(hours=1)).isoformat()),
               dict(runs[0], id=502, run_attempt=2), dict(runs[0], id=503, path="other")]
        self.assertEqual(len(p.history_sample(lane, runs + bad + runs, NOW)), 4)
        runs[0]["status"] = "in_progress"
        decisions = p.plan(inputs, now=NOW)
        self.assertEqual(decisions[-1]["status"], "HOLD_WORKER_ALREADY_RUNNING")
        self.assertNotIn(lane.name, p.shadow_queue(decisions, inputs, NOW)["proposed"])


if __name__ == "__main__":
    unittest.main()
