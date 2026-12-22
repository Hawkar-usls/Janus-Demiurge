"""Routing-only tests: fixtures never enter a model, checkpoint, or exam."""
import unittest
from unittest.mock import patch
from tools import conductor_live_experience_intake_r1 as i


class R8Routing(unittest.TestCase):
    def test_exact_cutoff_alias_conflict_and_canonical_scope(self):
        cutoff=i.event_time("2026-12-17T16:39:50Z")
        basis={"cutoff":cutoff,"context":4,"old_roots":{"spent"},
               "old_heads":{(i.DIRECT_REPO,"spent-head")},
               "old_features":{i.sha([9])}}
        def obj(root, outcome, family, feature, **opts):
            return {"root":root,"identity":{"repository":opts.get("repo",i.DIRECT_REPO),
                    "workflow":family,"attempt":opts.get("attempt",1),"head":opts.get("head",root)},
                    "run_metadata":{"created_at":opts.get("created","2026-12-18T00:00:00Z"),
                                    "conclusion":outcome},
                    "tasks":[{"observed_target":outcome,"input":{"job":"j","step":feature}}]}
        seen={r["root"]:r for r in [
            obj("f","failure","a",1),obj("s","success","a",2),
            obj("other","success","b",3),
            obj("spent","failure","b",4),obj("oldhead","failure","b",5,head="spent-head"),
            obj("old","failure","b",6,created="2026-12-17T16:39:50Z"),
            obj("foreign","failure","b",7,repo="Hawkar-usls/other"),
            obj("retry","failure","b",8,attempt=2),
            obj("alias","failure","b",9),obj("conflict","failure","b",10)]}
        report=i.r8_routing_inventory(seen,basis,encode=lambda w,j,s:[s],
               inventory=lambda objects,context:({r["root"]:r for r in objects},{i.sha([10])}))
        self.assertEqual(report["target_phase"],"R8")
        self.assertEqual(report["balance_bound"]["matched_workflows"],1)
        self.assertEqual(report["balance_bound"]["failure"]["at_least_missing"],5)
        self.assertEqual(report["preferred_failure_workflows"],["b"])
        self.assertEqual(set(report["families"]),{(i.DIRECT_REPO,"a")})
        self.assertEqual(report["excluded"]["noncanonical_or_retry"],2)
        self.assertEqual(report["excluded"]["old_source"],2)
        self.assertEqual(report["excluded"]["old_feature"],1)
        self.assertEqual(report["excluded"]["conflicting_feature"],1)
        self.assertEqual(report["excluded"]["before_cutoff"],1)

    def test_r8_adaptive_reverse_uses_canonical_wide_shared_budget(self):
        feasibility={"target_phase":"R8","balance_bound":{"failure":{"at_least_missing":6},
                     "success":{"at_least_missing":0},"matched_workflows":2},
                     "preferred_failure_workflows":[".github/workflows/real.yml"]}
        with patch.object(i,"fresh_failure_controls",side_effect=[([],[],1,[i.DIRECT_REPO,".github/workflows/real.yml"]),([],[],0,None)]) as probe:
            out,holds,reads,probes,allowance=i.adaptive_reverse_controls({}, {}, i.event_time("2026-12-17T00:00:00Z"),
                                           history={},feasibility=feasibility,budget=8)
        self.assertEqual((out,holds,reads,allowance),([],[],1,8))
        self.assertEqual(len(probes),1)
        for call in probe.call_args_list:
            self.assertEqual(call.kwargs["repository_scope"],i.DIRECT_REPO)
            self.assertTrue(call.kwargs["canonical_wide"])
            self.assertEqual(call.kwargs["preferred_workflows"],feasibility["preferred_failure_workflows"])
            self.assertLessEqual(call.kwargs["max_reads"],4)
