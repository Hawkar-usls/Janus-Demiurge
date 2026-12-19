import unittest

from ennead_lattice_r0 import (
    ROTATIONS, baseline_route, cyclic_route, dual_pillar_route,
    ennead_route, combined_route, invariants,
)


class EnneadLatticeR0Tests(unittest.TestCase):
    def test_142857_multiples_are_rotations(self):
        self.assertEqual(
            [142857 * n for n in range(1, 7)],
            [142857, 285714, 428571, 571428, 714285, 857142],
        )
        self.assertEqual(set(ROTATIONS), {142857, 285714, 428571, 571428, 714285, 857142})

    def test_seven_times_repetend(self):
        self.assertEqual(142857 * 7, 999999)

    def test_ennead_ring_wraps(self):
        self.assertEqual(ennead_route(8), {"node": 8, "successor": 0})
        self.assertEqual(ennead_route(9), {"node": 0, "successor": 1})

    def test_pillar_residues(self):
        self.assertEqual(dual_pillar_route(0), {"pillar_7": 0, "pillar_12": 0})
        self.assertEqual(dual_pillar_route(13), {"pillar_7": 6, "pillar_12": 1})

    def test_combined_does_not_choose_a_winner(self):
        bundle = combined_route(17)
        self.assertEqual(bundle.baseline, 17)
        self.assertEqual(bundle.cyclic, cyclic_route(17))
        self.assertEqual(bundle.ennead, ennead_route(17))
        self.assertEqual(bundle.dual_pillar, dual_pillar_route(17))

    def test_invalid_states_rejected(self):
        for value in (-1, True, 1.5, "3"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    baseline_route(value)

    def test_invariants_are_explicitly_non_authoritative(self):
        facts = invariants()
        self.assertTrue(facts["rotation_set_matches_multiples"])
        self.assertFalse(facts["authority"])
        self.assertFalse(facts["production"])
        self.assertFalse(facts["claims_biological_dna"])


if __name__ == "__main__":
    unittest.main()
