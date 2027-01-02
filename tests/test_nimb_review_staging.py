"""Git custody infrastructure tests; no neural training or synthetic lessons."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from tools import nimb_review_staging as n

def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.PIPE).decode().strip()

class ReviewStaging(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old = os.getcwd()
        self.addCleanup(os.chdir, self.old)
        root = Path(self.tmp.name)
        git("init", "--bare", str(root/"remote.git"))
        git("init", "-b", "main", str(root/"work"))
        os.chdir(root/"work")
        git("config", "user.name", "CI")
        git("config", "user.email", "ci@example.invalid")
        git("remote", "add", "origin", str(root/"remote.git"))
        Path("README").write_text("test repository")
        git("add", "README")
        git("commit", "-m", "source")
        self.base = git("rev-parse", "HEAD")
        git("push", "origin", "main")
    def commit(self, path, data):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data)
        git("add", path)
        git("commit", "-m", "review proposal")
        return git("rev-parse", "HEAD")
    def test_durable_no_main_write_and_replay(self):
        sha = self.commit("demiurge/conductor/state/receipt.json", "{}")
        a = n.stage("conductor", self.base, sha, "123", "1")
        self.assertEqual(a["status"], "HOLD_PENDING_REVIEW")
        self.assertFalse(a["main_admitted"])
        self.assertEqual(n.remote_head("refs/heads/main"), self.base)
        self.assertEqual(a, n.stage("conductor", self.base, sha, "123", "1"))
    def test_create_only_race_rejects_existing_ancestor(self):
        from unittest.mock import patch
        candidate = self.commit("demiurge/conductor/state/receipt.json", "{}")
        ref = "refs/heads/janus/nimb-review/conductor/123-1"
        original = n.remote_head
        calls = 0
        def raced(name):
            nonlocal calls
            value = original(name)
            if calls == 0:
                self.assertIsNone(value)
                git("push", "origin", self.base + ":" + ref)
            calls += 1
            return value
        with patch.object(n, "remote_head", side_effect=raced):
            with self.assertRaisesRegex(RuntimeError, "PARENT_MISMATCH"):
                n.stage("conductor", self.base, candidate, "123", "1")
        self.assertEqual(original(ref), self.base)
        
    def test_conflicting_retry_is_rejected(self):
        path = "demiurge/conductor/state/receipt.json"
        first = self.commit(path, "{}")
        n.stage("conductor", self.base, first, "123", "1")
        git("reset", "--hard", self.base)
        second = self.commit(path, '{"different":true}')
        with self.assertRaisesRegex(RuntimeError, "IMMUTABLE_CONFLICT"):
            n.stage("conductor", self.base, second, "123", "1")
        self.assertEqual(n.remote_head("refs/heads/janus/nimb-review/conductor/123-1"), first)
    def test_wrong_parent_and_scope_rejected(self):
        sha = self.commit("README", "unreviewed code")
        with self.assertRaisesRegex(RuntimeError, "SCOPE_HOLD"):
            n.stage("conductor", self.base, sha, "123", "1")
        with self.assertRaisesRegex(RuntimeError, "PARENT_MISMATCH"):
            n.stage("conductor", sha, sha, "123", "1")
    def test_native_other_attempt_rejected(self):
        sha = self.commit("janus_model/state/counterfactual-r311i/observations/124/1/witness.json", "{}")
        with self.assertRaisesRegex(RuntimeError, "WRONG_ATTEMPT"):
            n.stage("native-witness", self.base, sha, "123", "1")
    def test_native_attempt_is_durable_not_admitted(self):
        sha = self.commit("janus_model/state/counterfactual-r311i/observations/123/1/witness.json", "{}")
        r = n.stage("native-witness", self.base, sha, "123", "1")
        self.assertEqual(r["proposal_sha"], sha)
        self.assertFalse(r["promotion_authority"])
        self.assertEqual(n.remote_head("refs/heads/main"), self.base)

    def test_all_remaining_lanes_have_narrow_paths(self):
        root = "demiurge/conductor/state/SURVIVE_FRESH_PAIRED_R8/" + "a"*64 + "/" + "b"*64 + "/"
        cases = {
            "survive-retry": "demiurge/conductor/state/SURVIVE_HOMEOSTASIS_R4/receipt.json",
            "yo-custody": "janus_model/state/population-yo-r1/capsule.json",
            "organic-attestation": "janus_model/state/organic-continuity/attestations/check.json",
            "native-r65g": "janus_model/state/r65g-native-selective/" + "a"*64 + "/" + "b"*64 + "/result.json",
            "native-r65c": "janus_model/state/r65c-protected-exploration/" + "a"*64 + "/result.json",
            "native-reservation": "janus_model/state/r65d-native-homeostasis/" + "a"*64 + "/slot-1/reservation.json",
            "native-training": "janus_model/receipts/training-123.json",
            "native-reflection": "janus_model/outbox/decisions/decision-abc.json",
            "native-akinator": "janus_model/state/temporal-akinator-r32/123-1.json",
            "survive-r8-plan": root + "plan.json",
            "survive-comparison": root + "comparison/result.json",
        }
        for lane, path in cases.items():
            with self.subTest(lane=lane):
                self.assertTrue(n.allowed_path(lane, path, "123", "1"))
                self.assertFalse(n.allowed_path(lane, "README", "123", "1"))
        for agent in n.AGENTS:
            for arm in n.ARMS:
                lane = f"survive-worker-{agent}-{arm}"
                self.assertTrue(n.allowed_path(lane, root + f"workers/{agent}-{arm}/receipt.json", "123", "1"))
                self.assertFalse(n.allowed_path(lane, root + "comparison/result.json", "123", "1"))
        self.assertFalse(n.allowed_path("native-training", "janus_model/checkpoints/promoted.pt.bad", "123", "1"))
        self.assertFalse(n.allowed_path("native-training", "janus_model/receipts/training-124.json", "123", "1"))
        self.assertFalse(n.allowed_path("native-reflection", "janus_model/state/JANUS_MODEL_STATE.json", "123", "1"))
        self.assertFalse(n.allowed_path("native-reservation", "janus_model/state/r65d-native-homeostasis/" + "a"*64 + "/slot-3/reservation.json", "123", "1"))
        self.assertFalse(n.allowed_path("native-akinator", "janus_model/state/temporal-akinator-r32/123-2.json", "123", "1"))
    def test_mesh_parallel_lane_refs_do_not_collide(self):
        root = "demiurge/conductor/state/SURVIVE_FRESH_PAIRED_R8/" + "a"*64 + "/" + "b"*64 + "/workers/"
        first = self.commit(root + "SCOUT_DEMIHEAD_08-FIXED/receipt.json", "{}")
        a = n.stage("survive-worker-SCOUT_DEMIHEAD_08-FIXED", self.base, first, "123", "1")
        git("reset", "--hard", self.base)
        second = self.commit(root + "SCOUT_DEMIHEAD_08-ADAPTIVE/receipt.json", "{}")
        b = n.stage("survive-worker-SCOUT_DEMIHEAD_08-ADAPTIVE", self.base, second, "123", "1")
        self.assertNotEqual(a["ref"], b["ref"])
        self.assertEqual(n.remote_head("refs/heads/main"), self.base)
        with self.assertRaisesRegex(RuntimeError, "SCOPE_HOLD"):
            n.stage("survive-worker-SCOUT_DEMIHEAD_08-FIXED", self.base, second, "123", "1")
    def test_candidate_training_is_not_main_admission(self):
        sha = self.commit("janus_model/checkpoints/promoted.pt", "non-model git fixture")
        staged = n.stage("native-training", self.base, sha, "123", "1")
        self.assertFalse(staged["promotion_authority"])
        self.assertEqual(n.remote_head("refs/heads/main"), self.base)
        with self.assertRaisesRegex(RuntimeError, "SCOPE_HOLD"):
            n.stage("native-reflection", self.base, sha, "123", "1")
    def test_reservation_conflict_cannot_authorize_gradient(self):
        p = "janus_model/state/r65d-native-homeostasis/" + "a"*64 + "/slot-1/reservation.json"
        sha = self.commit(p, "{}")
        staged = n.stage("native-reservation", self.base, sha, "123", "1")
        self.assertEqual(staged["status"], "HOLD_PENDING_REVIEW")
        self.assertFalse(staged["main_admitted"])
        git("reset", "--hard", self.base)
        other = self.commit(p, '{"different":true}')
        with self.assertRaisesRegex(RuntimeError, "IMMUTABLE_CONFLICT"):
            n.stage("native-reservation", self.base, other, "123", "1")
        self.assertEqual(n.remote_head("refs/heads/main"), self.base)

    def test_r3_independent_review_refs(self):
        for lane, path in (
            ("research-spine", "janus_model/extensions/RESEARCH_SPINE_WAKE.json"),
            ("outcome-learning", "janus_model/state/JANUS_VERIFIED_OUTCOME_MEMORY.json"),
            ("rex-lifecycle", "rex/lifecycle_runs/ab/" + "a"*24 + ".json"),
        ):
            git("reset", "--hard", self.base)
            sha = self.commit(path, "{}")
            record = n.stage(lane, self.base, sha, "123", "1")
            self.assertEqual(record["status"], "HOLD_PENDING_REVIEW")
            self.assertFalse(record["main_admitted"])
            self.assertEqual(n.remote_head("refs/heads/main"), self.base)
            for other in ("research-spine", "outcome-learning", "rex-lifecycle"):
                if other != lane:
                    self.assertFalse(n.allowed_path(other, path, "123", "1"))

    def test_rex_receipt_is_append_only(self):
        path = "rex/lifecycle_runs/ab/" + "b"*24 + ".json"
        base = self.commit(path, "{}")
        sha = self.commit(path, '{"modified":true}')
        with self.assertRaisesRegex(RuntimeError, "IMMUTABLE_WITNESS"):
            n.validate_candidate("rex-lifecycle", base, sha, "123", "1")
        self.assertFalse(n.allowed_path("rex-lifecycle", "rex/lifecycle_runs/ab/latest.json", "123", "1"))

    def test_r4_three_lanes_and_scope(self):
        cases = {
            "survive-r7-plan": "demiurge/conductor/state/SURVIVE_FRESH_PAIRED_R7/" + "a"*64 + "/" + "b"*64 + "/plan.json",
            "native-observability": "janus_model/state/JANUS_WEIGHT_TELEMETRY.json",
            "rex-needs": "rex/need_proposals/generated/need_" + "a"*16 + ".json",
        }
        for lane, path in cases.items():
            git("reset", "--hard", self.base)
            sha = self.commit(path, "{}")
            receipt = n.stage(lane, self.base, sha, "123", "1")
            self.assertFalse(receipt["main_admitted"])
            self.assertEqual(n.remote_head("refs/heads/main"), self.base)
            for other in cases:
                if other != lane:
                    self.assertFalse(n.allowed_path(other, path, "123", "1"))
        self.assertFalse(n.allowed_path("rex-needs", "rex/specs/generated/need_"+"a"*16+".json", "123", "1"))
        self.assertFalse(n.allowed_path("native-observability", "janus_model/checkpoints/promoted.pt", "123", "1"))

class R65CAdmissionContract(unittest.TestCase):
    def setUp(self):
        from janus_model.extensions import temporal_address as t
        self.t = t
        self.plan = {"run": "50998894651", "attempt": "1", "parent": "a"*64}
        self.record = {"schema": "janus.phylogenesis.r311e.admission",
                       "force_scope": "SOURCE_REUSE_ONLY__NO_METHOD_OVERRIDE",
                       "promotion_authority": False,
                       "run": self.plan["run"], "attempt": "1", "parent": self.plan["parent"],
                       "plan_sha256": t.digest(self.plan), "forced": True,
                       "allow_training": False}
    def route(self, **changes):
        from tools.native_r65c_admission import research_route
        return research_route(self.plan, self.t.seal({**self.record, **changes}),
                              self.plan["parent"], self.plan["run"], "1")
    def test_forced_hold_does_not_crash_or_open_research(self):
        self.assertEqual(self.route(), "R65C_HOLD_FORCE_REQUEST_NO_RESEARCH_OVERRIDE")
    def test_admitted_method_not_diverted(self):
        self.assertEqual(self.route(allow_training=True), "R65C_SKIPPED_NATIVE_TRAINING_ADMITTED")
    def test_ordinary_hold_still_requires_remaining_research_gates(self):
        self.assertEqual(self.route(forced=False), "R65C_RESEARCH_ELIGIBLE_FOR_REMAINING_GATES")
    def test_reject_wrong_identity_and_authority(self):
        for changes in ({"parent":"b"*64}, {"run":"1"}, {"attempt":"2"},
                        {"plan_sha256":"b"*64}, {"promotion_authority":True},
                        {"forced":"true"}, {"allow_training":0}, {"force_scope":"OVERRIDE"}):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, "R65C_GATE"):
                    self.route(**changes)

class WorkflowPublicationPolicy(unittest.TestCase):
    def test_r3_pins_and_pending_wake(self):
        import hashlib
        import json
        root = Path(__file__).resolve().parents[1]
        pins = json.loads((root / "demiurge/JANUS_CONDUCTOR_POLICY.json").read_text())["workflow_blob_pins"]
        for lane in ("research-spine", "outcome-learning", "rex-lifecycle"):
            name = f"janus-{lane}.yml"
            data = (root / ".github/workflows" / name).read_bytes()
            self.assertEqual(pins[name], hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest())
            source = data.decode()
            self.assertIn(" " + lane + ' "${{ steps.', source)
            self.assertNotIn("git pull --rebase", source)
            if lane == "research-spine":
                self.assertIn("if: success() && steps.publish.outputs.unchanged == 'true'", source)
            elif lane == "outcome-learning":
                self.assertNotIn("gh workflow run", source)

    def test_no_direct_main_push_in_repaired_workflows(self):
        import re
        root = Path(__file__).resolve().parents[1] / ".github/workflows"
        for file in ("janus-demiurge-conductor.yml", "janus-native-model.yml",
                     "janus-survive-r6c-mesh.yml", "janus-survive-r8-admission.yml",
                     "janus-research-spine.yml", "janus-outcome-learning.yml", "janus-rex-lifecycle.yml",
                     "janus-survive-r7-admission.yml", "janus-native-observability.yml",
                     "janus-rex-need-discovery.yml", "aifc-causal-homeostasis-r15.yml"):
            with self.subTest(file=file):
                source = (root / file).read_text()
                self.assertNotRegex(source, r"git[^\n]*\bpush\s+origin\s+[^\n]*(?:HEAD:main|refs/heads/main)")
        self.assertNotIn("gh workflow run", (root / "janus-survive-r7-admission.yml").read_text())
        self.assertNotIn("gh workflow run", (root / "janus-rex-need-discovery.yml").read_text())
        homeostasis = (root / "aifc-causal-homeostasis-r15.yml").read_text()
        self.assertIn("pull-requests: write", homeostasis)
        self.assertLess(homeostasis.index("R15_CANDIDATE_READBACK=PASS"), homeostasis.index('git push origin "HEAD:refs/heads/$BRANCH"'))
        self.assertLess(homeostasis.index('git push origin "HEAD:refs/heads/$BRANCH"'), homeostasis.index("gh pr create"))
        native = (root / "janus-native-model.yml").read_text()
        self.assertIn("steps.homeostasis_reserve.outcome == 'success'", native)
        self.assertIn("training_lineage_persisted\":false", native)
        self.assertNotIn("JANUS_NATIVE_TRAINING_PERSIST=PASS", native)
        self.assertNotIn("R65D_DURABLE_RESERVATION=PASS", native)

if __name__ == "__main__":
    unittest.main()
