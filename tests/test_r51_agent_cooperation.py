"""Unit regression fixtures only; not a real-corpus capability attestation."""
import pathlib
import sys
import types
import unittest

# Load real source files without starting unrelated legacy world runtime.
package = types.ModuleType("janus_genesis")
package.__path__ = [str(pathlib.Path(__file__).resolve().parents[1] / "janus_genesis")]
sys.modules["janus_genesis"] = package
from janus_genesis.agent import JanusAgent
from janus_genesis.cooperative_sat import RestrictedTask, verify

class AgentCooperation(unittest.TestCase):
    def setUp(self):
        self.agent = JanusAgent({"gain": 1.0, "temperature": 1.0})

    def test_contradictory_branch_not_dropped(self):
        task = RestrictedTask(2, (((1, False),), ((2, False),)))
        branches = self.agent.split_task(task, 2)
        sub, fixed, mapping = branches[0]
        self.assertIn((), sub.clauses)
        self.assertEqual(self.agent.solve_subtask(sub, fixed, mapping), (False, None, 0.0))

    def test_mapping_preserves_original_variable_count(self):
        task = RestrictedTask(4, (((1, False),), ((4, False),)))
        rows = []
        for sub, fixed, mapping in self.agent.split_task(task, 4):
            solved, full, reward = self.agent.solve_subtask(sub, fixed, mapping)
            rows.append((fixed, mapping, solved, full))
        solved, full, _ = self.agent.merge_solutions(rows, task)
        self.assertTrue(solved)
        self.assertTrue(verify(task, full))
        self.assertEqual(len(full), 4)

    def test_reject_unverified_merge(self):
        task = RestrictedTask(2, (((1, False),),))
        self.assertEqual(self.agent.merge_solutions([({}, {}, True, [False, True])], task), (False, None, 0.0))

    def test_empty_and_contradictory(self):
        self.assertTrue(self.agent.solve_np_task(RestrictedTask(0, ()))[0])
        self.assertFalse(self.agent.solve_np_task(RestrictedTask(1, ((),)))[0])

    def test_unsat_never_enters_memory(self):
        task = RestrictedTask(1, (((1, False),), ((1, True),)))
        solved, _, _ = self.agent.solve_np_task(task, timeout=0.02)
        self.assertFalse(solved)
        self.assertEqual(self.agent.sat_memory, [])

if __name__ == "__main__":
    unittest.main(verbosity=2)
