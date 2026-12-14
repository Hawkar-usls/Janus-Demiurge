import unittest
from tools.conductor_live_experience_transfer_r11 import workflow_path
from tools.conductor_live_experience_atlas_metrics_r1 import loss_gain,paired_gain,forgetting
class AtlasPolicyTests(unittest.TestCase):
    def test_strict_path(self):
        self.assertTrue(workflow_path(".github/workflows/ci.yml"))
        for x in (".github/workflows/ci.yml@refs/heads/main","a/b/.github/workflows/ci.yml",None,".github/workflows/../ci.yml"):
            self.assertFalse(workflow_path(x))
    def test_missing_never_zero(self):
        self.assertEqual(paired_gain({"a":0.8,"b":0.2},{"a":0.7}),{"a":0.8-0.7})
        self.assertIsNone(forgetting([0.5,None]))
        self.assertIsNone(forgetting([0.5]))
    def test_metrics(self):
        self.assertAlmostEqual(loss_gain(2,1.8),0.1)
        self.assertAlmostEqual(forgetting([0.7,0.9,0.8]),0.1)
