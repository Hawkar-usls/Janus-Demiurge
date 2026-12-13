import unittest
from tools.arcus_elastic_context import plan_context

class ElasticContextPolicyTests(unittest.TestCase):
    def plan(self,parent,lengths,cap=512,fmt=8192):
        return plan_context(parent,lengths,attention_pairs=cap**2,checkpoint_limit=fmt)
    def test_no_unnecessary_expansion(self):
        self.assertEqual(self.plan(128,[40,128])["chosen"],128)
    def test_expansion_and_no_truncation(self):
        r=self.plan(128,[40,167,250,501,700])
        self.assertEqual(r["chosen"],512)
        self.assertEqual(r["extended_inputs"],3)
        self.assertEqual(r["over_budget_inputs"],1)
    def test_no_fixed_terminal_tier_in_rule(self):
        self.assertEqual(self.plan(512,[1025],2048)["chosen"],2048)
        self.assertEqual(self.plan(8192,[12000],16384,16384)["chosen"],16384)
    def test_budget_boundary(self):
        self.assertEqual(self.plan(128,[299],300)["chosen"],300)
        self.assertEqual(self.plan(128,[400],300)["chosen"],128)
    def test_budget_holds(self):
        with self.assertRaises(ValueError):self.plan(256,[100],128)
        with self.assertRaises(ValueError):self.plan(128,[0])
