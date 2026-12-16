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


class LiveExperienceEconomyTests(unittest.TestCase):
    # Original published experiments: read-only contract checks, no gradients.
    def test_semantic_duplicate_from_two_real_completed_experiments(self):
        from pathlib import Path
        from tools import conductor_live_experience_train_r1 as t
        root=Path("demiurge/conductor/state/LIVE_EXPERIENCE_SUCCESSORS_R1")
        paths=[root/"a9d4722f3408f710-a0d5365d30410e55",
               root/"a9d4722f3408f710-71bcf9d42778b380"]
        plans=[t.read(path/"plan.json") for path in paths]
        results=[t.read(path/"result.json") for path in paths]
        rows=[t.historical_rows(plan) for plan in plans]
        schedules=[t.witnessed_schedule(result,cohort,t.STEPS)
                   for result,cohort in zip(results,rows)]
        self.assertNotEqual(plans[0]["source"],plans[1]["source"])
        self.assertNotEqual(plans[0]["rows_sha256"],plans[1]["rows_sha256"])
        self.assertEqual(plans[0]["train_feature_frequencies"],plans[1]["train_feature_frequencies"])
        self.assertEqual(schedules[0],schedules[1])
        recipe=t.training_recipe("HEAD")
        self.assertEqual(t.experiment_key(plans[0],schedules[0],recipe),
                         t.experiment_key(plans[1],schedules[1],recipe))
        self.assertEqual(len(schedules[0]["OWN"]),0)
        self.assertEqual(len(schedules[0]["EXPERIENCE"]),12)
        self.assertEqual(len(schedules[0]["REPLAY_BALANCED"]),8)
        # Changes to actual selected live input, parent, recipe or corpus must
        # not be suppressed by the duplicate gate.
        import copy
        key=t.experiment_key(plans[0],schedules[0],recipe)
        changed=copy.deepcopy(schedules[0])
        changed["EXPERIENCE"][0][2]="success" if changed["EXPERIENCE"][0][2]=="failure" else "failure"
        self.assertNotEqual(key,t.experiment_key(plans[0],changed,recipe))
        self.assertNotEqual(key,t.experiment_key(dict(plans[0],parent="changed"),schedules[0],recipe))
        self.assertNotEqual(key,t.experiment_key(plans[0],schedules[0],"changed"))
        self.assertNotEqual(key,t.experiment_key(dict(plans[0],own_documents=[]),schedules[0],recipe))
