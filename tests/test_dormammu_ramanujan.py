"""Engineering fixtures only; real-data replay is a separate hosted CI step."""
import unittest
from janus_model.extensions.dormammu_ramanujan import lag_predictions, mock_features


class RamanujanReplayTests(unittest.TestCase):
    def test_gaussian_equivalence_and_prefix(self):
        a = lag_predictions([1.0, 2.0, 3.0])
        self.assertAlmostEqual(a["theta_lag"], a["gaussian_equivalent"], places=12)
        self.assertEqual(a["last"], 3.0)
        self.assertNotEqual(a["exponential"], a["theta_lag"])
        self.assertEqual(lag_predictions([3.0])["theta_lag"], 3.0)

    def test_bounds(self):
        for x in ([], [float("nan")], [float("inf")], [-1], [True], [1e13], [1.0]*9):
            with self.subTest(x=x), self.assertRaises(ValueError):
                lag_predictions(x)
        for x in (float("nan"), -0.1, 1.1, True):
            with self.subTest(x=x), self.assertRaises(ValueError):
                mock_features(x, {})

    def test_missing_and_conditioned_mock_features(self):
        cache = {}
        self.assertIsNone(mock_features(None, cache)["values"])
        self.assertFalse(cache)
        a = mock_features(0.0, cache)
        b = mock_features(1.0, cache)
        self.assertNotEqual(a["q"], b["q"])
        for result in (a, b):
            self.assertEqual(result["status"], "NUMERICAL_FEATURES_ONLY")
            for v in result["values"].values():
                self.assertEqual(v["status"], "CERTIFIED_SERIES_FEATURE_ESTIMATE")
        self.assertNotEqual(a["values"]["mock_theta_f"]["estimate"],
                            b["values"]["mock_theta_f"]["estimate"])
        self.assertEqual(len(cache), 2)


if __name__ == "__main__":
    unittest.main()
