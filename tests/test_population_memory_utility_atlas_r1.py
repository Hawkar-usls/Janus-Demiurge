import unittest
from tools.population_memory_utility_atlas_r1 import q_update,select
class UtilityTests(unittest.TestCase):
    # Policy fixtures only; runtime replay uses actual sealed R7.5A data.
    def test_update(self):
        self.assertAlmostEqual(q_update(0.,.6),.06)
        self.assertAlmostEqual(q_update(0.,-.6),-.06)
        self.assertAlmostEqual(q_update(0.,2),.1)
    def test_relevance_gate(self):
        base,pick,short=select({"a":.8,"b":.7,"c":.5,"d":.1},{"a":-.1,"b":.1,"c":0.,"d":1.})
        self.assertEqual((base,pick,short),("a","b",["a","b","c"]))
    def test_no_missing(self):
        with self.assertRaises(ValueError):select({"a":.8,"b":.7,"c":.5},{"a":1.})
    def test_deterministic_tie(self):
        self.assertEqual(select({"b":.8,"a":.8,"c":.6},{"a":0.,"b":0.,"c":0.})[:2],("a","a"))
