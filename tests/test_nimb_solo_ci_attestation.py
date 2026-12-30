"""Negative contract tests: no model weights, synthetic learning or promotion."""
import copy
import unittest
from unittest.mock import patch
from tools import nimb_solo_ci_attestation as gate

HEAD = "a" * 40
MAIN = "b" * 40

class SoloAttestation(unittest.TestCase):
    def setUp(self):
        self.pr = {"number": 1529, "state": "open", "draft": False,
                   "base": {"ref": "main", "sha": MAIN, "repo": {"full_name": gate.admission.n.REPO}},
                   "head": {"ref": "janus/nimb-review/research-spine/52637617517-1",
                            "sha": HEAD, "repo": {"full_name": gate.admission.n.REPO}}}
        self.checks = [{"name": name, "head_sha": HEAD, "status": "completed",
                        "conclusion": "success", "app": {"slug": app, "id": aid}}
                       for name, (app, aid) in gate.REQUIRED.items()]

    def assert_hold(self, pr=None, checks=None, source=True):
        with self.assertRaises(RuntimeError):
            gate.check_attestation(pr or self.pr, self.checks if checks is None else checks,
                                   MAIN, source_verified=source)

    def test_valid_evidence_is_not_publication_authority(self):
        result = gate.check_attestation(self.pr, self.checks, MAIN, source_verified=True)
        self.assertFalse(result["main_admitted"])
        self.assertFalse(result["promotion_authority"])

    def test_base_sha_change_is_rejected(self):
        pr = copy.deepcopy(self.pr)
        pr["base"]["sha"] = "c" * 40
        self.assert_hold(pr=pr)

    def test_review_veto_requires_no_approval_but_honors_changes_requested(self):
        gate.review_veto([])
        veto = {"id": 1, "user": {"login": "maintainer", "type": "User"},
                "state": "CHANGES_REQUESTED"}
        with self.assertRaises(RuntimeError):
            gate.review_veto([veto])
        gate.review_veto([veto, {**veto, "id": 2, "state": "DISMISSED"}])

    def test_exact_workflow_and_job_provenance(self):
        runs, jobs, checks = {}, {}, []
        for index, (name, (path, workflow_id)) in enumerate(gate.WORKFLOWS.items(), 1):
            run, job = str(index), str(index + 10)
            repo = gate.admission.n.REPO
            checks.append({"name": name, "id": int(job),
                "details_url": f"https://github.com/{repo}/actions/runs/{run}/job/{job}"})
            runs[run] = {"id": int(run), "path": path, "workflow_id": workflow_id,
                "event": "pull_request", "head_sha": HEAD, "head_branch": self.pr["head"]["ref"],
                "status": "completed", "conclusion": "success", "run_attempt": 1,
                "repository": {"full_name": repo}, "head_repository": {"full_name": repo},
                "pull_requests": [{"number": self.pr["number"], "base": self.pr["base"],
                                  "head": self.pr["head"]}]}
            jobs[run] = [{"id": int(job), "run_id": int(run), "run_attempt": 1,
                "name": name, "head_sha": HEAD, "status": "completed", "conclusion": "success",
                "check_run_url": f"https://api.github.com/repos/{repo}/check-runs/{job}"}]
        api = lambda path: runs[path.split("/")[2]]
        pages = lambda path, key: jobs[path.split("/")[2]]
        self.assertEqual(set(gate.workflow_evidence(self.pr, checks, MAIN, api, pages)),
                         set(gate.WORKFLOWS))
        for key, bad in (("workflow_id", 1), ("path", ".github/workflows/forged.yml"),
                         ("event", "push"), ("head_sha", "d"*40), ("conclusion", "failure")):
            old = runs["1"][key]
            runs["1"][key] = bad
            with self.assertRaises(RuntimeError):
                gate.workflow_evidence(self.pr, checks, MAIN, api, pages)
            runs["1"][key] = old
        jobs["1"][0]["run_attempt"] = 2
        with self.assertRaises(RuntimeError):
            gate.workflow_evidence(self.pr, checks, MAIN, api, pages)
        jobs["1"][0]["run_attempt"] = 1
        runs["1"]["pull_requests"] = []
        with self.assertRaises(RuntimeError):
            gate.workflow_evidence(self.pr, checks, MAIN, api, pages)

    def test_source_receipt_required(self):
        self.assert_hold(source=False)

    def test_missing_failed_skipped_pending_wrong_sha_and_wrong_app(self):
        self.assert_hold(checks=self.checks[:-1])
        for name in gate.REQUIRED:
            for changes in ({"conclusion": "failure"}, {"conclusion": "skipped"},
                            {"status": "in_progress"}, {"head_sha": "c"*40},
                            {"app": {"slug": "untrusted", "id": 1}}):
                checks = copy.deepcopy(self.checks)
                checks[next(i for i, c in enumerate(checks) if c["name"] == name)].update(changes)
                self.assert_hold(checks=checks)

    def test_ambiguous_duplicate_check_rejected(self):
        self.assert_hold(checks=self.checks + [self.checks[0]])

    def test_other_lanes_draft_closed_or_foreign_repo_rejected(self):
        for ref in ("janus/nimb-review/conductor/52637103613-1",
                    "janus/nimb-transport/research-spine/52637617517-1"):
            pr = copy.deepcopy(self.pr)
            pr["head"]["ref"] = ref
            self.assert_hold(pr=pr)
        for key, value in (("draft", True), ("state", "closed")):
            pr = copy.deepcopy(self.pr)
            pr[key] = value
            self.assert_hold(pr=pr)
        pr = copy.deepcopy(self.pr)
        pr["head"]["repo"]["full_name"] = "foreign/repo"
        self.assert_hold(pr=pr)

    def test_publication_decision_is_separate_and_non_merging(self):
        att = gate.check_attestation(self.pr, self.checks, MAIN, source_verified=True)
        decision = gate.publication_decision(
            self.pr, att, current_main=MAIN, current_head=HEAD,
            protected_merge_allowed=True, source_verified=True)
        self.assertEqual(decision["status"], "PREMERGE_SCOPE_AUTHORIZED_NO_MERGE")
        self.assertFalse(decision["merge_performed"])
        self.assertFalse(decision["main_admitted"])

    def test_publication_holds_without_protection_or_verified_source(self):
        att = gate.check_attestation(self.pr, self.checks, MAIN, source_verified=True)
        for allowed, source in ((False, True), (None, True), (True, False)):
            with self.assertRaises(RuntimeError):
                gate.publication_decision(
                    self.pr, att, current_main=MAIN, current_head=HEAD,
                    protected_merge_allowed=allowed, source_verified=source)

    def test_publication_rejects_stale_head_main_or_replayed_receipt(self):
        att = gate.check_attestation(self.pr, self.checks, MAIN, source_verified=True)
        for kwargs in ({"current_head": "c"*40}, {"current_main": "d"*40}):
            with self.assertRaises(RuntimeError):
                gate.publication_decision(
                    self.pr, att, protected_merge_allowed=True, source_verified=True,
                    **({"current_main": MAIN, "current_head": HEAD} | kwargs))
        for change in ({"head_sha": "c"*40}, {"pr": 1528},
                       {"source_run": "52637103613"}, {"main_admitted": True},
                       {"status": "HOLD_PENDING_REVIEW"}):
            with self.assertRaises(RuntimeError):
                gate.publication_decision(
                    self.pr, {**att, **change}, current_main=MAIN,
                    current_head=HEAD, protected_merge_allowed=True,
                    source_verified=True)

    def test_publication_conductor_is_not_eligible(self):
        att = gate.check_attestation(self.pr, self.checks, MAIN, source_verified=True)
        pr = copy.deepcopy(self.pr)
        pr["head"]["ref"] = "janus/nimb-review/conductor/52637103613-1"
        with self.assertRaises(RuntimeError):
            gate.publication_decision(
                pr, att, current_main=MAIN, current_head=HEAD,
                protected_merge_allowed=True, source_verified=True)

    def test_unverified_main_or_head_sha_rejected(self):
        pr = copy.deepcopy(self.pr)
        pr["head"]["sha"] = "invalid"
        self.assert_hold(pr=pr)
        with self.assertRaises(RuntimeError):
            gate.check_attestation(self.pr, self.checks, "invalid", source_verified=True)

if __name__ == "__main__":
    unittest.main()
