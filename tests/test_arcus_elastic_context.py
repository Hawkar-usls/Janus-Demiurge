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


from tools.arcus_elastic_context import recommend_budget

class ElasticBudgetPolicyTests(unittest.TestCase):
    # Policy fixtures only, never entered into JANUS learning or scoring.
    def rows(self,good=True,ratio=1):
        return [{"root":str(i%3),"feature_key":str(i),"tokens":200,
                 "target":c,"full":c if good else other,
                 "fixed":other if good else c,"full_cpu_ns":100*ratio,"fixed_cpu_ns":100}
                for i in range(6) for c,other in (("success","failure"),("failure","success"))]
    def decide(self,rows,over=1,rss=1000):
        return recommend_budget(previous_cap=512,inherited_context=128,rows=rows,
                                peak_rss_kib=rss,observed_over_cap=over)
    def test_no_evidence_no_growth(self):
        self.assertEqual(self.decide([])["recommended_cap"],512)
    def test_gain_and_demand_propose_growth_only(self):
        r=self.decide(self.rows())
        self.assertEqual(r["recommended_cap"],1024)
        self.assertFalse(r["authority"])
        self.assertTrue(r["requires_independent_maat"])
    def test_gain_without_demand_no_growth(self):
        self.assertEqual(self.decide(self.rows(),over=0)["recommended_cap"],512)
    def test_regression_or_cost_reduces(self):
        self.assertEqual(self.decide(self.rows(False))["recommended_cap"],256)
        self.assertEqual(self.decide(self.rows(ratio=3))["recommended_cap"],256)
        self.assertEqual(self.decide(self.rows(),rss=2**21)["recommended_cap"],256)
    def test_duplicates_do_not_satisfy_evidence(self):
        self.assertEqual(self.decide(self.rows()[:2]*20)["status"],"HOLD_INSUFFICIENT_PAIRED_EVIDENCE")
