import copy
import unittest
from unittest.mock import patch

from tools import conductor_closed_learning as lane


def fixture():
    prior_rows, parents, archives, batches, workers, feedback = {}, {}, {}, {}, {}, {}
    for i, agent in enumerate(lane.AGENTS, 1):
        parents[agent] = lane.digest(["parent", i])
        archives[agent] = lane.digest(["archive", i])
        prior_rows[agent] = {"SELECTIVE_DONOR": {
            "tensor": parents[agent], "archive": {"sha256": archives[agent]}, "optimizer_steps": 4,
        }}
        batches[agent] = [{"batch": lane.digest(["batch", i])}]
    champion = lane.digest("champion")
    prior = lane.sealed({
        "schema": "janus.champion_league.bidirectional.r1.result",
        "champion": champion, "production_promotion": False, "rows": prior_rows, "authority": False,
    })
    plan = lane.sealed({
        "schema": "janus.champion_league.async.r2.plan", "source": prior["sha256"],
        "champion": champion, "parents": parents, "archives": archives, "batches": batches,
        "steps": 1, "arms": list(lane.ARMS), "authority": False,
    })
    for agent in lane.AGENTS:
        rows = {}
        for arm in lane.ARMS:
            target = 2.0 if arm == "OWN" else (1.9 if agent == "CHAMPION" else 2.1)
            rows[arm] = {
                "operation": lane.digest({"plan": plan["sha256"], "recipient": agent,
                                         "arm": arm, "parent": parents[agent]}),
                "updates": 1, "optimizer_steps": 5, "tensor": lane.digest([agent, arm]),
                "trace": [{"batch_sha256": batches[agent][0]["batch"]}],
                "target_loss": target, "retention": True, "donor_steps": int(arm != "OWN"),
            }
        workers[agent] = lane.sealed({"agent": agent, "plan": plan["sha256"], "rows": rows,
                                      "authority": False})
        feedback[agent] = {"relative_gain_vs_own": (2 - rows["SELECTIVE_DONOR"]["target_loss"]) / 2,
                           "retention": True, "donor_steps": 1}
    result = lane.sealed({
        "source": prior["sha256"], "plan": plan["sha256"], "production_promotion": False,
        "status": "MATCHED_ASYNC_TRAINING_COMPLETE__INDEPENDENT_SKILL_HOLD",
        "exact_serial_parallel": True, "unique_research_updates": 6, "benchmark_replay_updates": 6,
        "physical_updates": 12, "feedback": feedback, "authority": False,
        "modes": {mode: {"workers": copy.deepcopy(workers)} for mode in ("parallel", "serial")},
    })
    intake = lane.sealed({"schema": "janus.epistemic.assimilation.r2.intake.v1", "groups": [],
                          "status": "HOLD_INCOMPLETE_TRAIN_COHORT", "authority": False})
    return prior, plan, result, intake


class ClosedLearningTests(unittest.TestCase):
    def replay(self, prior, plan, result, intake):
        with patch.object(lane, "R2", lane.R2.parent / prior["sha256"]):
            return lane.matched_feedback(prior, plan, result, intake)

    def test_measured_negative_feedback_keeps_cycle_open(self):
        report = self.replay(*fixture())
        self.assertEqual(report["blocked_transfer_recipients"], list(lane.AGENTS[1:]))
        self.assertEqual(report["transfer_status"], "HOLD_MATCHED_AGENT_RESULT")
        self.assertEqual(report["complete_cycles_credited"], 0)
        self.assertEqual(report["next_action"], "REQUIRE_FRESH_INDEPENDENT_TASK_AND_MATCHED_CONTROLS")
        self.assertFalse(report["independent_exam"])
        self.assertFalse(report["production_promotion"])

    def test_resealed_incorrect_improvement_is_rejected(self):
        prior, plan, result, intake = fixture()
        result["feedback"]["SCOUT_GENESIS_17"]["relative_gain_vs_own"] = 0.5
        result.pop("sha256")
        with self.assertRaisesRegex(ValueError, "RECORDED_FEEDBACK_MISMATCH"):
            self.replay(prior, plan, lane.sealed(result), intake)

    def test_unmatched_replay_and_candidate_authority_are_rejected(self):
        prior, plan, result, intake = fixture()
        result["independent_exam"] = True
        with self.assertRaisesRegex(ValueError, "RECEIPT_SEAL"):
            self.replay(prior, plan, result, intake)
        result.pop("sha256")
        result["production_promotion"] = True
        with self.assertRaisesRegex(ValueError, "LEAGUE_LINEAGE"):
            self.replay(prior, plan, lane.sealed(result), intake)

    def test_receiver_ignores_other_champion(self):
        report = self.replay(*fixture())
        with patch.object(lane, "published", return_value=report):
            self.assertIsNone(lane.native_feedback(lane.digest("different champion")))
            self.assertEqual(lane.native_feedback(report["champion"])["sha256"], report["sha256"])

    def test_live_intake_is_independent_of_historical_champion(self):
        # Unit-test doubles only; no learning evidence or promotion credit.
        report = self.replay(*fixture())
        live = {"trainer_stage": "HOLD_SUCCESS_RUN_COHORT_AND_PROSPECTIVE_EVALUATOR",
                "training_admitted": False, "gradient_updates_new": 0}
        with patch.object(lane, "published", return_value=report), \
                patch.object(lane, "live_training_feedback", return_value=live):
            result = lane.native_feedback(lane.digest("different champion"))
        self.assertEqual(result["live_experience_candidates"], live)
        self.assertNotIn("league_result", result)

    def test_live_intake_without_historical_receipt(self):
        import subprocess
        live = {"training_admitted": False, "gradient_updates_new": 0}
        with patch.object(lane, "published", side_effect=subprocess.CalledProcessError(1, "git")), \
                patch.object(lane, "live_training_feedback", return_value=live):
            result = lane.native_feedback(lane.digest("champion"))
        self.assertEqual(result["live_experience_candidates"], live)
        self.assertNotIn("league_result", result)


class AethiopicusCalendarTests(unittest.TestCase):
    # Mathematical reference cases and exhaustive calendar arithmetic:
    # never organic experience, neural training or independent skill credit.
    def test_reference_dates(self):
        from datetime import date
        from janus_model.extensions import arcus_aethiopicus as a
        for g,ec in (("2026-09-11",(2019,1,1)),("2026-12-15",(2019,4,6)),
                     ("2027-09-11",(2019,13,6)),("2027-09-12",(2020,1,1))):
            self.assertEqual(a.from_gregorian(date.fromisoformat(g)),ec)
            self.assertEqual(a.to_gregorian(*ec).isoformat(),g)

    def test_four_year_and_century(self):
        from janus_model.extensions import arcus_aethiopicus as a
        for y in (1,1900,2019,2099):
            self.assertEqual(a.start(y+4)-a.start(y),1461)
            for j in range(a.start(y),a.start(y+4)):
                self.assertEqual(a.to_jdn(*a.from_jdn(j)),j)
        self.assertEqual(a.start(2401)-a.start(2001),146100)
        self.assertEqual(a.start(2533)-a.start(2001),194313)
        for ec in ((2018,13,6),(2019,1,31),(0,1,1),(2019,14,1)):
            with self.assertRaises(ValueError): a.to_jdn(*ec)

    def test_clock_and_utc(self):
        from janus_model.extensions import arcus_aethiopicus as a
        for h in range(24):
            c=a.clock(h,17)
            self.assertEqual(a.local_hour(c["hour"],c["period"]),h)
        p=a.project("2026-12-14T21:00:00Z")
        self.assertEqual(p["ethiopic"],[2019,4,6])
        self.assertEqual(p["traditional_clock"]["period"],"night")
        self.assertEqual(p["traditional_clock"]["hour"],6)
        self.assertFalse(p["training_admitted"])
        with self.assertRaises(ValueError): a.project("2026-12-15T06:00:00")

    def test_computus_reference(self):
        from janus_model.extensions import arcus_aethiopicus as a
        for y,g in ((2017,"2025-04-20"),(2018,"2026-04-12"),(2019,"2027-05-02"),
                    (2020,"2028-04-16"),(2021,"2029-04-08")):
            self.assertEqual(a.bahire_hasab(y)["movable"]["fasika"]["gregorian"],g)
        p=a.bahire_hasab(2019)
        self.assertEqual((p["wenber"],p["abekte"],p["metqi"]),(13,23,7))
        self.assertEqual(p["movable"]["nineveh"]["gregorian"],"2027-02-22")
        self.assertEqual(p["fixed"]["genna"]["gregorian"],"2027-01-07")


class PagumePairContractTests(unittest.TestCase):
    def test_real_discovery_pair_and_rejection(self):
        from datetime import datetime
        from tools.conductor_live_experience_intake_r1 import pagume_pair
        # Real reference metadata from the pinned PAGUME discovery; this is
        # a structural unit test only, not independently observed training.
        failure={"repository":"Hawkar-usls/Janus-Demiurge","run_id":49481562620,
                 "run_attempt":1,"head":"e5ce7009cff384a1c6f50a702bb69893fb3614e7",
                 "workflow":".github/workflows/janus-demiurge-conductor.yml",
                 "created_at":"2026-12-15T06:42:44Z","source_conclusion":"failure"}
        control={**failure,"run_id":49481795405,
                 "head":"5ff46ea811c38ba63eceee7a805d9160bc99d35d",
                 "created_at":"2026-12-15T06:44:24Z","source_conclusion":"success"}
        cutoff=datetime.fromisoformat("2026-12-14T12:31:11+00:00")
        f,c,_=pagume_pair({**failure,"control":control},cutoff)
        self.assertEqual((f["run"],c["run"]),(49481562620,49481795405))
        for bad in (None,{**control,"head":failure["head"]},
                    {**control,"workflow":".github/workflows/other.yml"},
                    {**control,"source_conclusion":"failure"},
                    {**control,"created_at":"2026-12-14T12:00:00Z"}):
            with self.assertRaises(ValueError):
                pagume_pair({**failure,"control":bad},cutoff)


class SurviveIndividualRetentionTests(unittest.TestCase):
    def test_mean_gain_does_not_mask_single_regression(self):
        from tools.conductor_hereditary_successor_r1 import survive_retention
        before={"per_group":[{"root":"r1","task":"t1","target":"success","nll":1.0},
                             {"root":"r2","task":"t2","target":"failure","nll":1.0}]}
        after=copy.deepcopy(before)
        after["per_group"][0]["nll"]=0.8
        after["per_group"][1]["nll"]=1.01
        result=survive_retention(before,after,0.0005)
        self.assertFalse(result["passed"])
        self.assertEqual(result["regressed_groups"],1)
        after["per_group"][1]["nll"]=1.0004
        self.assertTrue(survive_retention(before,after,0.0005)["passed"])
    def test_probe_identity_and_risk_fail_closed(self):
        from tools.conductor_hereditary_successor_r1 import survive_retention
        a={"per_group":[{"root":"r","task":"t","target":"failure","nll":1.0}]}
        b=copy.deepcopy(a)
        b["per_group"][0]["task"]="other"
        with self.assertRaisesRegex(ValueError,"SURVIVE_PROBE_IDENTITY"):
            survive_retention(a,b,0.0005)
        with self.assertRaisesRegex(ValueError,"SURVIVE_RISK"):
            survive_retention(a,a,0.01)

    def test_survive_adaptive_learning_rate_is_bounded_and_fail_closed(self):
        from tools.conductor_hereditary_successor_r1 import survive_adaptive_lr, g1
        self.assertEqual(survive_adaptive_lr(-1.,g1.LR),g1.LR*.5)
        self.assertEqual(survive_adaptive_lr(0.,g1.LR),g1.LR)
        self.assertEqual(survive_adaptive_lr(1.,g1.LR),g1.LR)
        for value in (float("nan"),float("inf"),True):
            with self.assertRaisesRegex(ValueError,"SURVIVE_R2_LR"):
                survive_adaptive_lr(value,g1.LR)
        with self.assertRaisesRegex(ValueError,"SURVIVE_R2_LR"):
            survive_adaptive_lr(-1.,g1.LR*2)

    def test_survive_r3_displacement_two_class_constraints(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch runtime required")
        from tools.conductor_hereditary_successor_r1 import survive_project_displacement
        # Mathematical unit vectors only; never training evidence.
        refs=[torch.tensor([1.,0.,0.],dtype=torch.float64),
              torch.tensor([0.,1.,0.],dtype=torch.float64)]
        raw=torch.tensor([1.,2.,-3.],dtype=torch.float64)
        final,fallback=survive_project_displacement(raw,refs)
        self.assertFalse(fallback)
        self.assertTrue(torch.equal(final,torch.tensor([0.,0.,-3.],dtype=torch.float64)))
        self.assertTrue(all(float(torch.dot(final,r))<=0 for r in refs))
        self.assertTrue(float(final.norm())<=float(raw.norm()))
        safe=torch.tensor([-1.,-2.,3.],dtype=torch.float64)
        self.assertTrue(torch.equal(survive_project_displacement(safe,refs)[0],safe))
        with self.assertRaisesRegex(ValueError,"SURVIVE_R3_DELTA_BIND"):
            survive_project_displacement(torch.tensor([float("nan"),0.,0.],dtype=torch.float64),refs)

    def test_survive_r4_no_group_regression_and_current_gain_required(self):
        from tools.conductor_hereditary_successor_r1 import survive_homeostasis_accept
        # Unit contract only, not neural training data.
        initial=[1.]*8
        previous=[.9]*8
        self.assertTrue(survive_homeostasis_accept(previous,[.8]*8,initial,1.,.99))
        # A large aggregate gain cannot conceal one group's regression.
        self.assertFalse(survive_homeostasis_accept(previous,[.1]*7+[.90001],initial,1.,.99))
        self.assertFalse(survive_homeostasis_accept(previous,[.8]*8,initial,1.,1.))
        self.assertFalse(survive_homeostasis_accept([1.1]*8,[1.05]*8,initial,1.,.9))
        with self.assertRaisesRegex(ValueError,"SURVIVE_R4_FIT_FINITE"):
            survive_homeostasis_accept(previous,[float("nan")]*8,initial,1.,.9)

    def test_survive_r5_arcus_budget_adapts_without_held_scores(self):
        from tools.conductor_hereditary_successor_r1 import survive_arcus_ceiling
        self.assertEqual(survive_arcus_ceiling(.5,True,.5),1.)
        self.assertEqual(survive_arcus_ceiling(1.,True,.5),.5)
        self.assertEqual(survive_arcus_ceiling(.125,False,0.),.125)
        with self.assertRaisesRegex(ValueError,"SURVIVE_R5_ARCUS"):
            survive_arcus_ceiling(.5,True,1.)

    def test_survive_r5_importance_is_finite_and_bounded(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch runtime required")
        from tools.conductor_hereditary_successor_r1 import survive_importance
        # Mathematical unit contract, never neural training evidence.
        fit=[{"w":torch.tensor([0.,1.,3.])} for _ in range(8)]
        mas=[{"w":torch.tensor([0.,2.,4.])} for _ in range(8)]
        weights,summary=survive_importance(fit,mas)
        self.assertEqual(float(weights["w"][0]),0.)
        self.assertGreater(float(weights["w"][2]),float(weights["w"][1]))
        self.assertLessEqual(summary["w"]["combined_max"],10.)
        with self.assertRaisesRegex(ValueError,"SURVIVE_R5_IMPORTANCE_ROWS"):
            survive_importance(fit[:1],mas)

    def test_survive_r6_capsule_exact_roundtrip_and_identity_veto(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch runtime required")
        import tempfile
        from pathlib import Path
        from tools.conductor_hereditary_successor_r1 import (
            survive_importance, survive_save_protection, survive_restore_protection)
        # Codec unit contract only, not agent training or experimental evidence.
        rows=[{"w":torch.tensor([0.,1.,3.])} for _ in range(8)]
        maps={"fisher":{},"mas":{}}
        combined,_=survive_importance(rows,rows,maps=maps)
        anchor={"w":torch.tensor([.5,-.25,1.])}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"capsule"
            ref=survive_save_protection(path,{"agent":"unit","child_manifest":"unit"},
                                        maps,anchor,combined,{"arcus_next_ceiling":.5},
                                        origin="UNIT_CODEC_ONLY")
            meta,state=survive_restore_protection(path,ref)
            self.assertEqual(meta["state"]["arcus_next_ceiling"],.5)
            self.assertTrue(torch.equal(state["fisher"]["w"],maps["fisher"]["w"]))
            self.assertTrue(torch.equal(state["mas"]["w"],maps["mas"]["w"]))
            self.assertTrue(torch.equal(state["anchor"]["w"],anchor["w"]))
            with self.assertRaisesRegex(ValueError,"SURVIVE_CAPSULE_IDENTITY"):
                survive_restore_protection(path,{**ref,"identity":{"agent":"other"}})
            with (path/"fisher.json.gz").open("ab") as stream:
                stream.write(b"x")
            with self.assertRaisesRegex(ValueError,"SURVIVE_CAPSULE_ARCHIVE_HASH"):
                survive_restore_protection(path,ref)

    def test_survive_key_runtime_retry_rejects_unadmitted_context(self):
        import os
        from unittest.mock import patch
        from tools.conductor_hereditary_successor_r1 import key_runtime_retry_admission
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(ValueError,"SURVIVE_KEY_RETRY_SCOPE"):
                key_runtime_retry_admission()

    def test_survive_r6_strength_selection_is_bounded_and_fit_only(self):
        from tools.conductor_hereditary_successor_r1 import survive_strength_options, survive_select_strength
        self.assertEqual(survive_strength_options(1.),[1.,.5,2.])
        self.assertEqual(survive_strength_options(.125),[.125,.25])
        self.assertEqual(survive_strength_options(4.),[4.,2.])
        with self.assertRaisesRegex(ValueError,"SURVIVE_R6_STRENGTH"):
            survive_strength_options(0.)
        # Unit contract: failed proposals cannot win, even with better current loss.
        good={"accepted":True,"strength":1.,"scale":.5,"trials":[{"current_nll":.8}]}
        rejected={"accepted":False,"strength":.5,"scale":0.,"trials":[{"current_nll":.1}]}
        strong={"accepted":True,"strength":2.,"scale":.5,"trials":[{"current_nll":.8}]}
        better={"accepted":True,"strength":.5,"scale":.5,"trials":[{"current_nll":.7}]}
        self.assertIs(survive_select_strength([good,rejected,strong]),strong)
        self.assertIs(survive_select_strength([good,strong,better]),better)
        self.assertIsNone(survive_select_strength([rejected]))

    def test_survive_r6b_layer_pressure_and_reserved_validation(self):
        from tools.conductor_hereditary_successor_r1 import survive_layer_strength, survive_validation_gate
        self.assertEqual(survive_layer_strength(1.,.75),2.)
        self.assertEqual(survive_layer_strength(1.,.1),.5)
        self.assertEqual(survive_layer_strength(1.,.4),1.)
        self.assertEqual(survive_layer_strength(4.,1.),4.)
        self.assertEqual(survive_layer_strength(.125,0.),.125)
        self.assertTrue(survive_validation_gate([1.,1.],[1.,1.],[.9999,1.0001],.0005))
        self.assertFalse(survive_validation_gate([1.,1.],[1.,1.],[.5,1.0006],.0005))
        self.assertFalse(survive_validation_gate([1.,1.],[.9,.9],[.91,.9],.0005))
        with self.assertRaisesRegex(ValueError,"SURVIVE_R6B_LAYER_STRENGTH"):
            survive_layer_strength(1.,float("nan"))

    def test_survive_r6b_separate_importance_coefficients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch runtime required")
        from tools.conductor_hereditary_successor_r1 import survive_selective_weights
        from tools import native_causal_gradient_r60 as gradient
        model=torch.nn.Linear(2,1,bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.,1.]]))
        before={"weight":torch.zeros_like(model.weight)}
        refs=[{"weight":torch.tensor([[1.,-1.]])} for _ in range(8)]
        normalized={"fisher":{"weight":torch.tensor([[1.,0.]],dtype=torch.float64)},
                    "mas":{"weight":torch.tensor([[0.,1.]],dtype=torch.float64)}}
        effective,state,diagnostics=survive_selective_weights(
            model,before,refs,normalized,{"weight":{"fisher":1.,"mas":1.}},gradient)
        self.assertEqual(state["weight"],{"fisher":2.,"mas":.5})
        self.assertTrue(torch.equal(effective["weight"],torch.tensor([[1.,.25]],dtype=torch.float64)))
        self.assertEqual(diagnostics["weight"]["fisher"]["pressure"],1.)
        self.assertEqual(diagnostics["weight"]["mas"]["pressure"],0.)

    def test_survive_key_runtime_registry_all_stages_and_scope(self):
        from unittest.mock import patch
        from tools.conductor_hereditary_successor_r1 import (
            KEY_RUNTIME_STAGES, KEY_RUNTIME_RETRY_LIMIT, key_runtime_retry_selection)
        self.assertEqual([v[0] for v in KEY_RUNTIME_STAGES],
                         ["r2","r3","r4","r5","r6","r6b","r6b_control"])
        self.assertEqual(len({v[1] for v in KEY_RUNTIME_STAGES}),7)
        self.assertEqual(KEY_RUNTIME_RETRY_LIMIT,3)
        self.assertTrue(KEY_RUNTIME_STAGES[-1][2]["fixed_control"])
        with patch.dict("os.environ",{},clear=True):
            with self.assertRaisesRegex(ValueError,"SURVIVE_KEY_RETRY_SCOPE"):
                key_runtime_retry_selection(published=False)

    def test_r65f_measured_rejection_can_reach_existing_second_dose(self):
        # Replay the actual archived negative outcome without running a trainer.
        # Only the new run/corpus identifiers and runtime state are test doubles.
        import tempfile,shutil
        from pathlib import Path
        from unittest.mock import patch
        from tools import native_learning_homeostasis_r65d as h
        parent="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
        source=h.ROOT/parent/"slot-1"
        historical=h.read(Path("janus_model/receipts/training-49078977940.json"))
        run="99999999999";new_corpus="f"*64
        p={"run":run,"attempt":"1","parent":parent,"corpus":new_corpus,
           "phylogenesis_route":{"status":"HOLD_DESCENDANT_METHOD_EVIDENCE"}}
        original_read=h.read
        def read(path):
            if path==h.STATE:return {"checkpoint_sha256":parent}
            if path==Path("runtime/corpus/corpus_manifest.json"):
                return {"source_digest":p["corpus"],"anchor_is_training_source":False,
                        "evaluation_contract_sha256":historical["evaluation_contract_sha256"]}
            return original_read(path)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shutil.copytree(source,root/parent/"slot-1")
            with patch.object(h,"ROOT",root),patch.object(h,"hashfile",return_value=parent),patch.object(h,"read",side_effect=read),patch.dict("os.environ",{
                    "GITHUB_REPOSITORY":"Hawkar-usls/Janus-Demiurge","GITHUB_REF":"refs/heads/main",
                    "GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":run},clear=True):
                proposal=h.propose(p,parent)
                self.assertIsNotNone(proposal)
                self.assertEqual((proposal["slot"],proposal["steps"],proposal["lr"]),(2,6,h.LR))
                self.assertEqual(proposal["reason"],"R65F_REJECTED_POSITIVE_WITNESS_LOWER_DOSE")
                self.assertFalse(proposal["promotion_authority"])
                p["corpus"]=historical["source_digest"]
                self.assertIsNone(h.propose(p,parent))
                p["corpus"]=new_corpus
                used=root/parent/"slot-2/reservation.json"
                used.parent.mkdir();used.write_text("{}")
                self.assertIsNone(h.propose(p,parent))

    def test_r65g_transaction_and_actual_displacement(self):
        # Lightweight EGO contract jobs have no torch; mandatory CPU CI
        # separately verifies the runtime before executing this test.
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch runtime required")
        import copy,random
        from tools.native_selective_plasticity_r65g import actual_step_transaction,p01c_displacement
        model=torch.nn.Linear(2,1,bias=False)
        with torch.no_grad():model.weight.zero_()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.1)
        generator=torch.Generator().manual_seed(13)
        state=copy.deepcopy(model.state_dict());opt=copy.deepcopy(optimizer.state_dict())
        rng=torch.get_rng_state().clone();sampler=generator.get_state().clone();py=random.getstate()
        def propose():
            optimizer.zero_grad()
            model.weight.grad=torch.tensor([[-1.,-1.]])
            optimizer.step()
            torch.rand(1);torch.rand(1,generator=generator);random.random()
        def protect(before):
            return p01c_displacement(model,before,{"weight":torch.tensor([[1.,0.]])},{"weight"})
        rejected=actual_step_transaction(model,optimizer,generator,propose,protect,lambda:1.,lambda x:False)
        self.assertFalse(rejected["accepted"])
        self.assertTrue(rejected["protection"]["corrected"])
        self.assertTrue(torch.equal(model.weight,state["weight"]))
        self.assertEqual(optimizer.state_dict(),opt)
        self.assertTrue(torch.equal(torch.get_rng_state(),rng))
        self.assertTrue(torch.equal(generator.get_state(),sampler))
        self.assertEqual(random.getstate(),py)
        accepted=actual_step_transaction(model,optimizer,generator,propose,protect,lambda:0.,lambda x:True)
        self.assertTrue(accepted["accepted"])
        self.assertLessEqual(float(model.weight[0,0].detach()),1e-7)
        self.assertGreater(float(model.weight[0,1].detach()),0.)

    def test_r65g_agent_missing_receipt_holds(self):
        from unittest.mock import patch
        from tools import native_selective_plasticity_r65g as r
        with patch.object(r.lane,"published",side_effect=ValueError("missing")):
            result=r.preflight()
        self.assertTrue(result["status"].startswith("HOLD"))
        self.assertFalse(result["authority"])

    def test_r65g_matched_fit_gate_preserves_each_group(self):
        from tools.native_selective_plasticity_r65g import fit_gate
        initial={"memory":[1.]*8,"validation":[1.,1.]}
        previous={"memory":[.99]*8,"validation":[1.,1.]}
        self.assertTrue(fit_gate(initial,previous,{"memory":[.98]*8,"validation":[.99,1.],"current":.9},1.))
        self.assertFalse(fit_gate(initial,previous,{"memory":[.1]*7+[.99001],"validation":[.99,1.],"current":.9},1.))
        self.assertFalse(fit_gate(initial,previous,{"memory":[.98]*8,"validation":[.9,1.0006],"current":.9},1.))
        self.assertFalse(fit_gate(initial,previous,{"memory":[.98]*8,"validation":[.99,1.],"current":1.},1.))

    def test_r65g_negative_agent_evidence_never_runs_trainer(self):
        from unittest.mock import patch
        from tools import native_selective_plasticity_r65g as r
        with patch.object(r,"preflight",return_value={"status":"HOLD_AGENT_MATCHED_EVIDENCE","authority":False}), \
             patch.object(r,"run_matched") as train:
            self.assertEqual(r.execute_if_admitted()["status"],"HOLD_AGENT_MATCHED_EVIDENCE")
            train.assert_not_called()

    def test_survive_r6c_direction_selection_and_budget(self):
        from tools.survive_pareto_r6c import select_direction
        def candidate(name,loss,memory,passed=True):
            return {"direction":name,"decision":{"accepted":passed,"trials":[
                {"pass":passed,"validation_pass":passed,"current_nll":loss,"memory_nll":memory}]}}
        fixed=candidate("FIXED",.9,[.99]*8)
        adaptive=candidate("ADAPTIVE",.8,[.98]*8)
        self.assertIs(select_direction([fixed,adaptive],[1.]*8),adaptive)
        adaptive["decision"]["trials"][0]["current_nll"]=.9
        self.assertIs(select_direction([fixed,adaptive],[1.]*8),adaptive)
        adaptive["decision"]["trials"][0]["memory_nll"]=[.99]*8
        self.assertIs(select_direction([fixed,adaptive],[1.]*8),fixed)
        rejected=candidate("ADAPTIVE",.1,[.1]*8,False)
        self.assertIs(select_direction([fixed,rejected],[1.]*8),fixed)
        self.assertIsNone(select_direction([candidate("FIXED",.9,[.99]*8,False),rejected],[1.]*8))
        fixed["decision"]["trials"]*=6
        with self.assertRaisesRegex(ValueError,"R6C_BUDGET"):
            select_direction([fixed,adaptive],[1.]*8)

    def test_survive_r6c_paired_search_restores_raw_and_rejects_all(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch runtime required")
        from tools.survive_pareto_r6c import paired_search
        m=torch.nn.Linear(1,1,bias=False)
        with torch.no_grad():m.weight.fill_(1.)
        before={"weight":torch.zeros_like(m.weight)}
        seen=[]
        def direction(scale):
            def apply():
                seen.append(float(m.weight.detach().item()))
                with torch.no_grad():m.weight.mul_(scale)
                return {"scale":scale}
            return apply
        def fit():
            x=float(m.weight.detach().item())
            return [1.-x*.1]*8,1.-x*.2
        result=paired_search(m,before,direction(.5),direction(.75),fit,lambda:[.9,.9],
            [1.]*8,[1.]*8,1.,[1.,1.],[1.,1.],ceiling=1.)
        self.assertEqual(seen,[1.,1.])
        self.assertEqual(result["selected"],"ADAPTIVE")
        self.assertEqual(result["search_evaluations"],2)
        self.assertEqual(float(m.weight.detach().item()),.75)
        with torch.no_grad():m.weight.fill_(1.)
        result=paired_search(m,before,direction(.5),direction(.75),fit,lambda:[2.,2.],
            [1.]*8,[1.]*8,1.,[1.,1.],[1.,1.],ceiling=1.)
        self.assertIsNone(result["selected"])
        self.assertEqual(result["search_evaluations"],10)
        self.assertTrue(torch.equal(m.weight,before["weight"]))

    def test_survive_r6c_fresh_partition_firewall(self):
        from tools.conductor_survive_r6c_r1 import validate_partitions
        def row(n,label):
            return {"root":str(n),"task":"t"+str(n),"feature_sha256":"f"+str(n),"target":label,
                    "identity":{"repository":"repo","head":"h"+str(n),"workflow":"a" if n%2 else "b"}}
        def rows(start,n):
            return [row(start+i,"success" if i%2 else "failure") for i in range(n)]
        memory,old,hist=rows(0,8),rows(8,4),rows(12,12)
        fit,val,held=rows(24,6),rows(30,2),rows(32,4)
        validate_partitions(memory,old,hist,fit,val,held)
        held[0]["feature_sha256"]=fit[0]["feature_sha256"]
        with self.assertRaisesRegex(ValueError,"R6C_PARTITION_OVERLAP"):
            validate_partitions(memory,old,hist,fit,val,held)
        held[0]["feature_sha256"]="f32"
        held[0]["identity"]["head"]=memory[0]["identity"]["head"]
        with self.assertRaisesRegex(ValueError,"R6C_COMMIT_OVERLAP"):
            validate_partitions(memory,old,hist,fit,val,held)

    def test_survive_r6c_mesh_task_identity_and_overlap(self):
        from tools.conductor_survive_r6c_r1 import task_matrix,overlap_witness
        agents=["SCOUT_DEMIHEAD_08","SCOUT_INAIHR_03"]
        jobs=task_matrix(agents)
        self.assertEqual(len(jobs),6)
        self.assertEqual(len({(v["agent"],v["arm"]) for v in jobs}),6)
        with self.assertRaisesRegex(ValueError,"R6C_TASK_AGENT"):
            task_matrix([agents[0],agents[0]])
        witness=overlap_witness([{"training_started_ns":1,"training_finished_ns":5},
                                 {"training_started_ns":2,"training_finished_ns":4},
                                 {"training_started_ns":5,"training_finished_ns":8}])
        self.assertEqual(witness["peak_overlapping_worker_intervals"],2)
        self.assertIsNone(witness["speedup"])



class DirectFreshPairTests(unittest.TestCase):
    def test_direct_metadata_pair_excludes_duplicate_heads_and_uses_existing_budget(self):
        from tools.conductor_live_experience_intake_r1 import direct_pair_options, event_time, DIRECT_REPO, identity
        cutoff=event_time("2026-12-15T18:22:41Z")
        # Actual public run references used only for an offline policy test;
        # no API observation or training candidate is created by this fixture.
        def row(run,workflow,head,created,label):
            return {"repository":DIRECT_REPO,"run_id":run,"run_attempt":1,
                    "head":head,"workflow":workflow,"created_at":created,"source_conclusion":label}
        mesh=".github/workflows/janus-survive-r6c-mesh.yml"
        spine=".github/workflows/janus-research-spine.yml"
        past=row(49623837168,mesh,"73c412b56024357acaba86226795cd868a64d407","2026-12-15T19:10:05Z","failure")
        repeat={**past,"run_id":49623820662,"created_at":"2026-12-15T19:10:00Z"}
        f=row(49614896552,spine,"878ae5961489d94e7d6895c0b5ce49284a44eb55","2026-12-15T18:26:35Z","failure")
        c=row(49643061030,spine,"b51f63dbb3fe410c213a04b84176f79aff32dbc4","2026-12-15T20:44:26Z","success")
        seen={lane.digest(identity(past)):{"identity":identity(past),"run_metadata":{"created_at":past["created_at"],"conclusion":"failure"}}}
        choices=direct_pair_options([repeat,f],[c],seen,cutoff,5)
        self.assertEqual(len(choices),1)
        self.assertEqual(choices[0][1]["run_id"],f["run_id"])
        self.assertEqual(direct_pair_options([f],[c],seen,cutoff,4),[])
        # A full active window cannot suppress archival discovery; budget still applies.
        from tools import conductor_live_experience_intake_r1 as intake
        with patch.object(intake,"LIMIT",1):
            self.assertEqual(direct_pair_options([f],[c],seen,cutoff,5),
                             direct_pair_options([repeat,f],[c],seen,cutoff,5))
            self.assertEqual(len(direct_pair_options([f],[c],seen,cutoff,5)),1)
            self.assertEqual(direct_pair_options([f],[c],seen,cutoff,4),[])
        self.assertEqual(direct_pair_options([f],[{**c,"workflow":mesh}],seen,cutoff,5),[])

    def test_fresh_control_rotation_does_not_starve_unprobed_family(self):
        from tools.conductor_live_experience_intake_r1 import success_probe_priority,event_time
        cutoff=event_time("2026-12-15T18:22:41Z")
        a=("Hawkar-usls/janus-meta-registry",".github/workflows/janus-keymaster-db-json-sync.yml")
        b=("Hawkar-usls/janus-meta-registry",".github/workflows/janus-public-source-intake.yml")
        c=("Hawkar-usls/Janus-Demiurge",".github/workflows/janus-research-spine.yml")
        def row(key,label,head,root):
            return {"root":root,"identity":{"repository":key[0],"workflow":key[1],"head":head},
                    "run_metadata":{"created_at":"2026-12-16T01:12:18Z","conclusion":label}}
        families={a:{"failure":[row(a,"failure","a"*40,"a")],"success":[]},
                  b:{"failure":[row(b,"failure","b"*40,"b")],"success":[row(b,"success","b"*40,"bb")]},
                  c:{"failure":[row(c,"failure","c"*40,"c")],"success":[row(c,"success","d"*40,"d")]}}
        order=lambda history: sorted(families.items(),key=lambda item:success_probe_priority(item,set(),cutoff,history))
        self.assertEqual(order({a:5,b:2,c:0})[0][0],b)
        self.assertEqual(order({a:5,b:6,c:0})[0][0],a)
        self.assertEqual(order({a:5,b:6,c:0})[-1][0],c)


class DigestionIntakeTests(unittest.TestCase):
    """Transport policy fixtures only; never produce live training examples."""
    def test_reverse_control_real_source_contract_and_read_budget(self):
        from tools import conductor_live_experience_intake_r1 as intake
        repo="Hawkar-usls/janus-meta-registry"
        workflow=".github/workflows/janus-cross-organ-source-witness.yml"
        cutoff=intake.event_time("2026-12-15T18:22:41Z")
        control_ident={"repository":repo,"workflow":workflow,"head":"a"*40,"run":1,"attempt":1}
        control_root=intake.sha(control_ident)
        known={control_root:{"root":control_root,"identity":control_ident,"sha256":"b"*64,
                             "run_metadata":{"created_at":"2026-12-16T01:00:00Z","conclusion":"success"}}}
        m={"id":2,"run_attempt":1,"head_sha":"c"*40,"path":workflow,"head_branch":"main",
           "status":"completed","conclusion":"failure","created_at":"2026-12-16T02:00:00Z",
           "updated_at":"2026-12-16T02:01:00Z","event":"push",
           "repository":{"full_name":repo},"head_repository":{"full_name":repo}}
        jobs={"total_count":1,"jobs":[{"id":3,"run_id":2,"name":"test","status":"completed",
             "conclusion":"failure","steps":[{"number":1,"name":"prepare","status":"completed","conclusion":"success"},
                                               {"number":2,"name":"verify","status":"completed","conclusion":"failure"}]}]}
        call=[]
        def api(endpoint):
            call.append(endpoint)
            if "workflows/" in endpoint:return {"workflow_runs":[m]}
            if "/jobs?" in endpoint:return jobs
            return m
        out,holds,reads,probe=intake.fresh_failure_controls(known,{"sha256":"d"*64},cutoff,
                                                           max_reads=4,history={},read_api=api)
        self.assertEqual((len(out),holds,reads,len(call)),(1,[],4,4))
        self.assertEqual(probe,[repo,workflow])
        self.assertFalse(out[0]["training_admitted"])
        self.assertFalse(out[0]["authority"])
        self.assertEqual(out[0]["archive_discovery"]["control_root"],control_root)
        self.assertEqual(out[0]["run_metadata"]["conclusion"],"failure")
        self.assertEqual(intake.fresh_failure_controls(known,{},cutoff,max_reads=3,history={},read_api=api)[2],0)
        m["head_sha"]=control_ident["head"]
        out,holds,reads,_=intake.fresh_failure_controls(known,{},cutoff,max_reads=4,history={},read_api=api)
        self.assertEqual((out,holds,reads),([],[],1))
        m["head_sha"]="c"*40;m["created_at"]="2026-12-15T17:00:00Z"
        out,holds,reads,_=intake.fresh_failure_controls(known,{},cutoff,max_reads=4,history={},read_api=api)
        self.assertEqual((out,holds,reads),([],[],1))

    def test_reverse_control_rotates_without_reprobing_first_family(self):
        from tools import conductor_live_experience_intake_r1 as intake
        cutoff=intake.event_time("2026-12-15T18:22:41Z")
        repo="Hawkar-usls/janus-meta-registry"
        keys=[(repo,".github/workflows/"+w+".yml") for w in ("a","b")]
        rows={}
        for i,key in enumerate(keys):
            ident={"repository":repo,"workflow":key[1],"head":str(i)*40,"run":i+1,"attempt":1}
            root=intake.sha(ident)
            rows[root]={"root":root,"identity":ident,"sha256":"a"*64,
                        "run_metadata":{"created_at":"2026-12-16T00:00:00Z","conclusion":"success"}}
        empty=lambda _:{"workflow_runs":[]}
        args=dict(max_reads=4,read_api=empty)
        self.assertEqual(intake.fresh_failure_controls(rows,{},cutoff,history={},**args)[3],list(keys[0]))
        self.assertEqual(intake.fresh_failure_controls(rows,{},cutoff,history={keys[0]:1},**args)[3],list(keys[1]))

    def test_reverse_budget_adapts_to_necessary_condition_deficits(self):
        from tools import conductor_live_experience_intake_r1 as intake
        def bounds(failure,success,matched=3):
            return {"balance_bound":{"failure":{"at_least_missing":failure},
                                     "success":{"at_least_missing":success},
                                     "matched_workflows":matched}}
        self.assertEqual(intake.reverse_probe_allowance(None,12),4)
        self.assertEqual(intake.reverse_probe_allowance(bounds(3,0),12),12)
        self.assertEqual(intake.reverse_probe_allowance(bounds(3,1),12),9)
        self.assertEqual(intake.reverse_probe_allowance(bounds(3,0,1),12),9)
        self.assertEqual(intake.reverse_probe_allowance(bounds(1,0),12),4)
        self.assertEqual(intake.reverse_probe_allowance(bounds(0,3),12),4)
        self.assertEqual(intake.reverse_probe_allowance(bounds(3,0),3),3)

    def test_adaptive_reverse_sweep_rotates_and_spends_only_actual_reads(self):
        from tools import conductor_live_experience_intake_r1 as intake
        repo="Hawkar-usls/janus-meta-registry"
        cutoff=intake.event_time("2026-12-15T18:22:41Z")
        rows={}
        keys=[(repo,".github/workflows/"+v+".yml") for v in ("a","b","c","d")]
        for j,key in enumerate(keys):
            ident={"repository":repo,"workflow":key[1],"head":str(j)*40,"run":j+1,"attempt":1}
            root=intake.sha(ident)
            rows[root]={"root":root,"identity":ident,"sha256":"a"*64,
                        "run_metadata":{"created_at":"2026-12-16T00:00:00Z","conclusion":"success"}}
        calls=[]
        def empty(endpoint):
            calls.append(endpoint)
            return {"workflow_runs":[]}
        bound={"balance_bound":{"failure":{"at_least_missing":3},
                               "success":{"at_least_missing":0},"matched_workflows":3}}
        out,holds,used,probes,allowance=intake.adaptive_reverse_controls(
            rows,{},cutoff,history={},feasibility=bound,read_api=empty)
        self.assertEqual((out,holds,used,allowance),([],[],4,12))
        self.assertEqual(probes,[list(k) for k in keys])
        self.assertEqual(len(set(calls)),4)
        self.assertEqual(len(rows),4)

    def test_adaptive_reverse_sweep_stops_when_deficit_closes(self):
        from tools import conductor_live_experience_intake_r1 as intake
        def bounds(failure,success):
            return {"balance_bound":{"failure":{"at_least_missing":failure},
                                     "success":{"at_least_missing":success},"matched_workflows":3}}
        # Transport test doubles only: no training or admission.
        with patch.object(intake,"fresh_failure_controls",
                          return_value=([{"root":"new"}],[],4,["repo","workflow"])) as probe:
            out,holds,used,probes,allowance=intake.adaptive_reverse_controls(
                {},{},None,history={},feasibility=bounds(3,0),
                assess=lambda view,cutoff: bounds(0,0))
        self.assertEqual((len(out),holds,used,allowance,probe.call_count),(1,[],4,12,1))
        # Transport policy only: archive exceeds the bounded active window.
        archived={"old-1":{}, "old-2":{}}
        with patch.object(intake,"LIMIT",1), patch.object(intake,"fresh_failure_controls",
                return_value=([{"root":"new"}],[],4,["repo","workflow"])):
            out,holds,used,probes,allowance=intake.adaptive_reverse_controls(
                archived,{},None,history={},feasibility=bounds(3,0),
                assess=lambda view,cutoff: bounds(0,0))
            self.assertEqual((out,holds,used),([{"root":"new"}],[],4))
            self.assertEqual(set(archived),{"old-1","old-2"})

    def test_acquisition_does_not_confuse_lower_loss_with_new_correct_decisions(self):
        from tools.conductor_survive_r6c_r1 import task_acquisition
        def score(offset,labels,predictions):
            return {"per_group":[{"root":str(offset+i),"task":str(offset+i),"target":label,
                                  "prediction":prediction,"nll":.1}
                                 for i,(label,prediction) in enumerate(zip(labels,predictions))]}
        labels=["success","failure"]
        before=score(0,labels,["success","success"])
        better=score(0,labels,labels)
        old=score(2,labels,labels)
        report=task_acquisition(before,better,old,old)
        self.assertTrue(report["functional_gain_local"])
        self.assertEqual((report["new_correct"],report["lost_previous"]),(1,0))
        self.assertFalse(report["independent_exam"])
        self.assertFalse(task_acquisition(before,before,old,old)["functional_gain_local"])
        self.assertFalse(task_acquisition(before,better,old,score(2,labels,["success","success"]))["functional_gain_local"])


class FreshDeficitPriorityTests(unittest.TestCase):
    def test_fresh_control_never_spends_capture_on_historical_or_seen_head(self):
        from tools import conductor_live_experience_intake_r1 as i
        repo="Hawkar-usls/Janus-Demiurge"
        workflow=".github/workflows/janus-survive-r6c-mesh.yml"
        cutoff=i.event_time("2026-12-15T18:22:41Z")
        failure={"root":"prior-negative","identity":{"head":"a"*40},
                 "run_metadata":{"created_at":"2026-12-16T01:00:00Z"}}
        def row(run,head,stamp):
            return {"repository":repo,"workflow":workflow,"run_attempt":1,
                    "run_id":run,"head":head,"created_at":stamp,"source_conclusion":"success"}
        old=row(1,"b"*40,"2026-11-30T01:00:00Z")
        same=row(2,"a"*40,"2026-12-16T00:00:00Z")
        seen=row(3,"c"*40,"2026-12-16T00:00:00Z")
        early=row(4,"d"*40,"2026-12-15T23:00:00Z")
        late=row(5,"e"*40,"2026-12-16T02:00:00Z")
        args=dict(cutoff=cutoff,old_roots=set(),seen_heads={(repo,"c"*40)})
        self.assertIsNone(i.fresh_control_candidate([old,same,seen],[failure],**args))
        self.assertEqual(i.fresh_control_candidate([old,late,early],[failure],**args),early)
        self.assertIsNone(i.fresh_control_candidate([late],[failure],
            cutoff=cutoff,old_roots={"prior-negative"},seen_heads=set()))

    def test_real_committed_fresh_feasibility_audit_is_source_only(self):
        # Lightweight EGO jobs do not have torch. KEY CPU CI runs this contract.
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch runtime required")
        from tools import conductor_live_experience_intake_r1 as i
        queue=i.ROOT/"latest.json"
        if not queue.is_file():
            self.skipTest("real committed queue required")
        report=i.read(queue)
        # The receipt may predate R7 completion. Reconstruct the current
        # publication cutoff from full Git history and audit the entire archive
        # (including old conflicting labels) before the active window is chosen.
        cutoff=i.current_intake_cutoff()
        if cutoff is None:
            self.skipTest("fresh successor cutoff not established")
        source={}
        for path in sorted((i.ROOT/"candidates").glob("*.json")):
            obj=i.read(path)
            i.validate_candidate(obj,path.stem)
            source[path.stem]=obj
        for row in report["roots"]:
            self.assertEqual(source[row["root"]]["sha256"],row["receipt_sha256"])
        result=i.r6c_fresh_failure_feasibility(source,cutoff)
        if result is None:
            self.skipTest("R6C predecessor or unresolved plan not available")
        self.assertEqual(result["scope"],"EXACT_SOURCE_ENCODER_ONLY__NOT_COHORT_ADMISSION")
        self.assertGreater(result["context"],0)
        self.assertTrue(all(all(v>0 for v in item.values()) for item in result["families"].values()))
        self.assertTrue(all(v>=0 for v in result["excluded"].values()))

        balance=result["balance_bound"]
        self.assertEqual(balance["scope"],"UPPER_BOUND_ONLY__NO_ADMISSION")
        for label in ("success","failure"):
            part=balance[label]
            self.assertEqual(part["at_least_missing"],
                             max(0, 6-min(part["features"],part["heads"],part["roots"])))

    def test_pagume_roster_requires_same_manifest_and_bounded_names(self):
        from tools import conductor_live_experience_intake_r1 as i
        manifest="9413382530ec51ac09009d01adf5a36f600a621e"
        ledger={"manifest_sha":manifest}
        packet={"manifest":{"commit":manifest},"admitted_repositories":["Simptomat","Janus-Demiurge"]}
        self.assertEqual(i.pagume_members(packet,ledger),["Hawkar-usls/Simptomat"])
        self.assertFalse(i.pagume_members(packet,{}))
        for bad in ([".."],["a/b"],["x","X"],[None],[],["a"]*129):
            self.assertFalse(i.pagume_members({**packet,"admitted_repositories":bad},ledger))

    def test_pagume_residual_budget_and_rotation(self):
        from tools import conductor_live_experience_intake_r1 as i
        cutoff=i.event_time("2026-12-15T18:22:41Z")
        repos=["Hawkar-usls/Simptomat",i.PAGUME_REPO]
        calls=[]
        def empty(endpoint):
            calls.append(endpoint)
            return {"workflow_runs":[]}
        def check(previous, budget):
            return i.fleet_failures({}, {}, cutoff, {"members":repos}, previous,
                                    max_reads=budget,read_api=empty)[1]
        self.assertEqual(check({},3)["reads"],0)
        first=check({},4)
        second=check(first,4)
        self.assertEqual(first["reads"]+second["reads"],len(calls))
        self.assertCountEqual(first["probes"]+second["probes"],repos)
        self.assertFalse(second["new_roots"])

    def test_pagume_failure_replays_committed_attempt_and_rejects_drift(self):
        from tools import conductor_live_experience_intake_r1 as i
        root="2745b3dbaf33edc1ba9e8fabc0b661e0a5b5568f729e6c63b8ecbc8e911befdb"
        path=i.ROOT/"candidates"/(root+".json")
        if not path.is_file():
            self.skipTest("committed Simptomat attempt required")
        source=i.read(path)
        i.validate_candidate(source,root)
        ident=source["identity"]
        repo=ident["repository"]
        run=ident["run"]
        listing={**source["run_metadata"],"id":run,"run_attempt":ident["attempt"],
                 "head_sha":ident["head"],"path":ident["workflow"],"head_branch":"main",
                 "status":"completed","repository":{"full_name":repo},"head_repository":{"full_name":repo}}
        job=source["observed_jobs"][0]
        jobs={"total_count":1,"jobs":[{**job,"status":"completed","run_id":run,"conclusion":"failure",
              "steps":[{**s,"status":"completed","conclusion":s["outcome"]} for s in job["steps"]]}]}
        snapshot={"members":[repo],"sha256":"783df06f3a56c7644ba3a3c61b85f301bbe632f6680935fc9990e9b03cb8ae27",
                  "commit":"023aad7def6a07ffab55263250272bfc4e6297ac"}
        ledger={"manifest_sha":"9413382530ec51ac09009d01adf5a36f600a621e","sha256":source["rubicon_receipt"]}
        calls=[]
        def api(endpoint):
            calls.append(endpoint)
            if "status=failure" in endpoint:return {"workflow_runs":[listing]}
            if "/jobs?" in endpoint:return jobs
            return listing
        def replay(seen):
            return i.fleet_failures(seen,ledger,i.event_time("2026-12-15T18:22:41Z"),
                                    snapshot,{},max_reads=4,read_api=api)
        # Test transport only. Real encoder checks run against the full queue above.
        with patch.object(i,"r6c_fresh_failure_feasibility",return_value={"families":{repo:1}}):
            rows,audit=replay({})
            self.assertEqual((audit["reads"],len(calls),audit["new_roots"]),(4,4,[root]))
            self.assertEqual(rows[0]["tasks"],source["tasks"])
            self.assertFalse(rows[0]["training_admitted"] or rows[0]["authority"])
            self.assertEqual(replay({root:source})[1]["reads"],1)
            jobs["jobs"][0]["run_id"]+=1
            rows,audit=replay({})
            self.assertFalse(rows)
            self.assertIn("FLEET_JOB",audit["holds"][0]["reason"])


class ProspectiveFairSourceSchedulingTests(unittest.TestCase):
    # Structural scheduling fixtures only: not training or exam evidence.
    def test_no_first_workflow_monopoly(self):
        from tools.conductor_live_experience_source_policy import source_round_robin
        first = [("first", i) for i in range(15)]
        second = [("second", i) for i in range(5)]
        third = [("third", i) for i in range(4)]
        got = list(source_round_robin([first, second, third]))[:12]
        self.assertEqual(got, [(source, i) for i in range(4)
                               for source in ("first", "second", "third")])

    def test_empty_and_exhausted_sources_preserve_remaining_events(self):
        from tools.conductor_live_experience_source_policy import source_round_robin
        self.assertEqual(list(source_round_robin([[], [1], [2, 3, 4], []])), [1, 2, 3, 4])
        self.assertEqual(list(source_round_robin([])), [])


class G66CanonicalFailureInventoryTests(unittest.TestCase):
    # Source-routing unit doubles only. No training or exam evidence.
    def test_excludes_conflicting_historical_duplicate_and_external_features(self):
        from tools import conductor_live_experience_intake_r1 as i
        cutoff=i.event_time("2026-12-15T00:00:00Z")
        def obs(root,repo,head,stamp,workflow,entries,attempt=1):
            return {"identity":{"repository":repo,"head":head,"workflow":workflow,"attempt":attempt},
                    "run_metadata":{"created_at":stamp},
                    "tasks":[{"input":{"job":"job","step":feature},"observed_target":target}
                             for feature,target in entries]}
        repo=i.DIRECT_REPO
        fresh="2026-12-16T00:00:00Z";old="2026-12-14T00:00:00Z"
        workflow=".github/workflows/a.yml"
        data={
            "old":obs("old",repo,"a",old,workflow,[("known","failure")]),
            "one":obs("one",repo,"b",fresh,workflow,[("known","failure"),("ambiguous","failure"),("new","failure")]),
            "two":obs("two",repo,"b",fresh,workflow,[("new","failure"),("ambiguous","success")]),
            "external":obs("external","Hawkar-usls/other","c",fresh,workflow,[("external","failure")]),
            "retry":obs("retry",repo,"d",fresh,workflow,[("retry","failure")],attempt=2),
        }
        out=i.g66_canonical_failure_inventory(data,cutoff,
                   encode=lambda w,j,s,c:list(s.encode()),context=128)
        self.assertEqual(out["counts"]["failure"],{"features":1,"roots":2,"heads":1,"workflows":1})
        self.assertEqual(out["counts"]["success"]["features"],0)
        self.assertEqual(out["excluded"],{"external":1,"retry":1,"encoding":0,
                                          "historical_feature":1,"conflicting_feature":1})
        self.assertTrue(out["prioritize_failure_discovery"])
        self.assertFalse(out["training_admitted"] or out["authority"] or out["independent_exam"])


    def test_encoding_audit_accounts_for_class_and_age_without_admission(self):
        from tools import conductor_live_experience_intake_r1 as i
        cutoff=i.event_time("2026-12-15T00:00:00Z")
        def obj(repo,stamp,entries,attempt=1):
            return {"identity":{"repository":repo,"workflow":".github/workflows/a.yml",
                                "head":"a"*40,"attempt":attempt},
                    "run_metadata":{"created_at":stamp},
                    "tasks":[{"input":{"job":"job","step":name},"observed_target":label}
                             for name,label in entries]}
        fresh="2026-12-16T00:00:00Z";old="2026-12-14T00:00:00Z"
        data={
            "fresh":obj(i.DIRECT_REPO,fresh,[("fits","success"),("rescue","failure"),
                    ("long","failure"),("secret","failure"),("leak","success")]),
            "old":obj(i.DIRECT_REPO,old,[("leak","failure")]),
            "external":obj("Hawkar-usls/other",fresh,[("rescue","failure")]),
            "retry":obj(i.DIRECT_REPO,fresh,[("rescue","failure")],attempt=2),
        }
        def encode(w,j,s,c):
            if s in ("secret","leak"):return None
            ids=[1]*(4 if s=="fits" else 20)
            return None if c is not None and len(ids)>c else ids
        def compact(w,j,s,c):
            return [1]*(8 if s=="rescue" else 16)
        audit=i.g66_encoding_exclusion_audit(data,cutoff,encode=encode,
            compact_encode=compact,explain_rejection=lambda w,j,s:
                {"secret":"secret_scrub","leak":"leak_pattern"}[s],context=10)
        self.assertEqual(audit["excluded_encoding_total"],5)
        self.assertEqual(audit["by_age"]["fresh"]["failure"]["compact_rescue"],1)
        self.assertEqual(audit["by_age"]["fresh"]["failure"]["compact_over_context"],1)
        self.assertEqual(audit["by_age"]["fresh"]["failure"]["secret_scrub"],1)
        self.assertEqual(audit["by_age"]["historical"]["failure"]["leak_pattern"],1)
        self.assertFalse(audit["training_admitted"] or audit["independent_exam"] or audit["authority"])

    def test_control_preference_only_breaks_fair_rotation_ties(self):
        from tools import conductor_live_experience_intake_r1 as i
        cutoff=i.event_time("2026-12-15T00:00:00Z")
        repo=i.DIRECT_REPO
        a=".github/workflows/a.yml";b=".github/workflows/b.yml"
        seen={w:{"identity":{"repository":repo,"head":str(n)*40,"workflow":w,"attempt":1},
                 "run_metadata":{"created_at":"2026-12-16T00:00:00Z","conclusion":"success"}}
              for n,w in enumerate((a,b),1)}
        pref=i.g66_control_preference({"success_workflows":[a,b],"failure_workflows":[a]})
        self.assertEqual(pref,[b])
        def probe(history):
            return i.fresh_failure_controls(seen,{},cutoff,max_reads=4,history=history,
                repository_scope=repo,preferred_workflows=pref,
                read_api=lambda endpoint:{"workflow_runs":[]})[3]
        self.assertEqual(probe({}),[repo,b])
        self.assertEqual(probe({(repo,b):2}),[repo,a])

    def test_scoped_reverse_probe_never_queries_external_organ(self):
        from tools import conductor_live_experience_intake_r1 as i
        stamp="2026-12-16T00:00:00Z"
        seen={}
        for repo in ("Hawkar-usls/other",i.DIRECT_REPO):
            ident={"repository":repo,"workflow":".github/workflows/a.yml","head":"a"*40,
                   "run":1,"attempt":1}
            seen[i.sha(ident)]={"identity":ident,"run_metadata":{"created_at":stamp,"conclusion":"success"}}
        calls=[]
        out,holds,reads,probe=i.fresh_failure_controls(seen,{},i.event_time("2026-12-15T00:00:00Z"),
            max_reads=4,history={},repository_scope=i.DIRECT_REPO,
            read_api=lambda endpoint:(calls.append(endpoint) or {"workflow_runs":[]}))
        self.assertEqual((out,holds,reads,probe),([],[],1,[i.DIRECT_REPO,".github/workflows/a.yml"]))
        self.assertEqual(len(calls),1)
        self.assertTrue(calls[0].startswith("repos/"+i.DIRECT_REPO+"/"))
