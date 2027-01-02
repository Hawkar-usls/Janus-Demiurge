"""Contract tests for AFTERGLOW uncertainty calibration; no synthetic data used as scientific evidence."""
import unittest
from datetime import date,timedelta
from afterglow_uncertainty_calibration_r1 import fit,predict

class Contract(unittest.TestCase):
    def test_future_only_and_unknown_regime(self):
        rows=[{"date":str(date(2024,1,1)+timedelta(days=i-1)),
               "regime":"known","predicted_gain":3.0,"realized_gain":2.0,
               "feature_vector":[float(i)]} for i in range(1,65)]
        m=fit(rows)
        self.assertFalse(predict(m,date_iso="2024-03-01",regime="known",
                                 predicted_gain=3,feature_vector=[40])["abstain"])
        self.assertEqual(predict(m,date_iso="2024-03-01",regime="unseen",
                                 predicted_gain=3,feature_vector=[40])["reason"],"UNKNOWN_CONDITIONS")
        with self.assertRaises(ValueError):
            predict(m,date_iso="2024-02-20",regime="known",predicted_gain=3,feature_vector=[40])
    def test_drift_abstention(self):
        rows=[{"date":str(date(2024,1,1)+timedelta(days=i-1)),
               "regime":"known","predicted_gain":10.0,
               "realized_gain":9.0 if i<=31 else -10.0,
               "feature_vector":[1.]} for i in range(1,60)]
        m=fit(rows)
        self.assertTrue(m["drift_detected"])
        self.assertEqual(predict(m,date_iso="2024-03-01",regime="known",
                                 predicted_gain=10,feature_vector=[1])["reason"],"TEMPORAL_DRIFT")

if __name__=="__main__":unittest.main()
