import unittest
from tools.population_diversity_atlas_gea_r1 import distance,profile,select,subset_metrics
class GEAPolicyTests(unittest.TestCase):
    # Unit policy fixtures only; no synthetic learning or evaluation evidence.
    def test_distance(self):
        self.assertAlmostEqual(distance((1,0,0),(0,1,0)),1)
        self.assertAlmostEqual(distance((1,2,3),(1,2,3)),0)
    def test_zero_rejected(self):
        with self.assertRaises(ValueError):distance((0,0,0),(1,2,3))
    def test_novelty_can_preserve_specialist(self):
        a,b,r=select({"a":(.9,.9,.9),"b":(.89,.89,.89),"c":(.99,.99,.1)})
        self.assertEqual(a,["a","b"])
        self.assertIn("c",b)
        self.assertGreater(r["c"]["novelty"],r["a"]["novelty"])
    def test_missing_domain_rejected(self):
        with self.assertRaises(ValueError):profile({"anchor":1.})
    def test_repeated_identity_rejected(self):
        with self.assertRaises(ValueError):subset_metrics(["a","a"],{"a":{}})
