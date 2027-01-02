import copy
import json
import unittest
from unittest.mock import patch

from tools import nimb_conductor_auto_admit as m
from tools import nimb_evidence_attestation


class ConductorAutoAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.head = "a" * 40
        self.main = "b" * 40
        self.merged = "c" * 40
        self.ref = "janus/nimb-review/conductor/123-1"
        self.pr = {
            "number": 7, "state": "open", "draft": False,
            "mergeable": True, "mergeable_state": "clean",
            "base": {"sha": self.main}, "head": {"sha": self.head, "ref": self.ref},
        }
        self.run = {"event": "pull_request", "run_attempt": 1,
                    "head_sha": self.head, "head_branch": self.ref}
        self.check = {
            "id": 456, "name": "hereditary-contract", "head_sha": self.head,
            "status": "completed", "conclusion": "success", "app": {"id": 15368},
            "details_url": "https://github.com/Hawkar-usls/Janus-Demiurge/actions/runs/789/job/456",
        }
        self.job = {
            "id": 456, "run_id": 789, "run_attempt": 1, "name": "hereditary-contract",
            "head_sha": self.head, "status": "completed", "conclusion": "success",
        }

    def test_exact_ci_provenance(self):
        def api(path):
            return self.run if path == "actions/runs/789" else self.job
        with patch.object(m.a, "pages", return_value=[self.check]), \
             patch.object(m.a, "api", side_effect=api), \
             patch.object(m.a, "ci_run", return_value=self.run), \
             patch.object(m.a.n, "out", return_value=self.head + " " + self.main), \
             patch.object(m.pr_ci, "verify_ci_run") as exact:
            self.assertEqual(m.verified_ci(self.pr), ("789", "1"))
            exact.assert_called_once_with("789", "1", self.ref, self.head, "7", self.main)

    def test_carrier_ci_is_bound_to_exact_second_parent(self):
        ref = self.ref.replace("nimb-review", "nimb-transport")
        carrier = {**self.pr, "head": {"sha": self.head, "ref": ref}}
        run = {**self.run, "head_branch": ref}
        original = "d" * 40
        with patch.object(m.a, "pages", return_value=[self.check]), \
             patch.object(m.a, "api", side_effect=[run, self.job]), \
             patch.object(m.a, "ci_run", return_value=run), \
             patch.object(m.a.n, "out", return_value=f"{self.head} {original} {self.main}"), \
             patch.object(m.pr_ci, "verify_ci_run") as exact:
            self.assertEqual(m.verified_ci(carrier), ("789", "1"))
            exact.assert_called_once_with("789", "1", ref, self.head, "7", self.main)
        for bad in (f"{self.head} {self.main}", f"{self.head} {original} {original}",
                    f"{self.head} {original} {self.main} {'e'*40}"):
            with patch.object(m.a.n, "out", return_value=bad):
                with self.assertRaisesRegex(RuntimeError, "CONDUCTOR_CI_PARENT"):
                    m.ci_base(self.head, True)

    def test_explicit_recovery_requires_matching_source_and_carrier_base(self):
        env = {"GITHUB_REPOSITORY": m.a.n.REPO, "GITHUB_REF": "refs/heads/main",
               "GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_SHA": self.main}
        ref = self.ref.replace("nimb-review", "nimb-transport")
        original = "d" * 40
        row = {"source_sha": "e"*40, "proposal_sha": original}
        run = {**self.run, "head_sha": self.head, "head_branch": ref}
        pr = {**self.pr, "head": {"sha": self.head, "ref": ref}}
        with patch.dict(m.os.environ, env, clear=True), \
             patch.object(m.a, "current_main", return_value=self.main), \
             patch.object(m.a.n, "out", side_effect=lambda *args: self.main if args == ("rev-parse", "HEAD") else f"{self.head} {original} {self.main}"), \
             patch.object(m.a, "source_run", return_value={"path": ".github/workflows/janus-demiurge-conductor.yml"}), \
             patch.object(m.a, "receipts", return_value={self.ref: row}), \
             patch.object(m.a, "api", return_value=pr), \
             patch.object(m.a, "propose_one") as propose, \
             patch.object(m.a, "verify") as scope, \
             patch.object(m.a, "pages", return_value=[run]), \
             patch.object(m.pr_ci, "request_pr_contract_ci", return_value=("789", "2")) as ci, \
             patch.object(m, "admit") as admit:
            m.process_source("123", "1", "7")
            propose.assert_not_called()
            scope.assert_called_once_with("7", False, dispatch=False, expected_head=self.head)
            ci.assert_called_once_with(ref, self.head, "7", self.main, branch_pattern=m.CONDUCTOR_REF)
            admit.assert_called_once_with("789", "2")
            admit.reset_mock()
            pr["head"]["ref"] = ref.replace("123-1", "124-1")
            with self.assertRaisesRegex(RuntimeError, "CONDUCTOR_RECOVERY_PR"):
                m.process_source("123", "1", "7")
            admit.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "CONDUCTOR_AUTO_SCOPE"):
                m.process_source("123", "1")

    def test_missing_failed_spoofed_or_stale_ci_fails_closed(self):
        for field, value in (("app", {"id": 1}), ("head_sha", "d" * 40),
                             ("conclusion", "failure"), ("id", 999)):
            with self.subTest(field=field):
                check = {**self.check, field: value}
                with patch.object(m.a, "pages", return_value=[check]), \
                     patch.object(m.a, "api", side_effect=[self.run, self.job]), \
                     patch.object(m.a, "ci_run", return_value=self.run):
                    with self.assertRaises(RuntimeError):
                        m.verified_ci(self.pr)
        with patch.object(m.a, "pages", return_value=[]):
            with self.assertRaisesRegex(RuntimeError, "CONDUCTOR_CI_MISSING"):
                m.verified_ci(self.pr)

    def test_workflow_dispatch_and_unbound_pr_ci_rejected(self):
        with patch.object(m.a, "pages", return_value=[self.check]), \
             patch.object(m.a, "api", return_value={**self.run, "event": "workflow_dispatch"}):
            with self.assertRaisesRegex(RuntimeError, "CONDUCTOR_CI_EVENT"):
                m.verified_ci(self.pr)
        with patch.object(m.a, "pages", return_value=[self.check]), \
             patch.object(m.a, "api", return_value=self.run), \
             patch.object(m.a, "ci_run", return_value=self.run), \
             patch.object(m.a.n, "out", return_value=self.head + " " + self.main), \
             patch.object(m.pr_ci, "verify_ci_run", side_effect=RuntimeError("CI_PR_ASSOCIATION")):
            with self.assertRaisesRegex(RuntimeError, "CI_PR_ASSOCIATION"):
                m.verified_ci(self.pr)

    def test_source_job_admits_inline_only_after_exact_pr_ci(self):
        env = {"GITHUB_REPOSITORY": m.a.n.REPO, "GITHUB_REF": "refs/heads/main",
               "GITHUB_EVENT_NAME": "workflow_run", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_SHA": self.main}
        row = {"source_sha": self.main, "proposal_sha": self.head}
        run = {**self.run, "head_sha": self.head, "head_branch": self.ref}
        with patch.dict(m.os.environ, env, clear=True), \
             patch.object(m.a, "current_main", return_value=self.main), \
             patch.object(m.a.n, "out", return_value=self.main), \
             patch.object(m.a, "source_run", return_value={
                "path": ".github/workflows/janus-demiurge-conductor.yml"}), \
             patch.object(m.a, "receipts", return_value={self.ref: row}), \
             patch.object(m.a, "propose_one", return_value=self.pr), \
             patch.object(m.a, "verify") as scope, \
             patch.object(m.a, "pages", return_value=[run]), \
             patch.object(m.pr_ci, "request_pr_contract_ci", return_value=("789", "2")) as ci, \
             patch.object(m, "admit") as admit:
            m.process_source("123", "1")
            scope.assert_called_once_with("7", False, dispatch=False, expected_head=self.head)
            ci.assert_called_once_with(self.ref, self.head, "7", self.main,
                                       branch_pattern=m.CONDUCTOR_REF)
            admit.assert_called_once_with("789", "2")
            admit.reset_mock()
            ci.side_effect = RuntimeError("CI failed")
            with self.assertRaisesRegex(RuntimeError, "CI failed"):
                m.process_source("123", "1")
            admit.assert_not_called()

    def test_stale_producer_cannot_create_or_admit_proposal(self):
        env = {"GITHUB_REPOSITORY": m.a.n.REPO, "GITHUB_REF": "refs/heads/main",
               "GITHUB_EVENT_NAME": "workflow_run", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_SHA": self.main}
        with patch.dict(m.os.environ, env, clear=True), \
             patch.object(m.a, "current_main", return_value=self.main), \
             patch.object(m.a.n, "out", return_value=self.main), \
             patch.object(m.a, "source_run", return_value={
                "path": ".github/workflows/janus-demiurge-conductor.yml"}), \
             patch.object(m.a, "receipts", return_value={self.ref: {
                "source_sha": "d" * 40, "proposal_sha": self.head}}), \
             patch.object(m.a, "propose_one") as propose, \
             patch.object(m, "admit") as admit:
            with self.assertRaisesRegex(RuntimeError, "CONDUCTOR_SOURCE_NOT_CURRENT_MAIN"):
                m.process_source("123", "1")
            propose.assert_not_called()
            admit.assert_not_called()

    def run_admission(self, *, changed=None, reviews=None, source_error=None):
        env = {"GITHUB_REPOSITORY": m.a.n.REPO, "GITHUB_REF": "refs/heads/main",
               "GITHUB_EVENT_NAME": "workflow_run", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_SHA": self.main}
        pr = copy.deepcopy(self.pr)
        if changed:
            pr.update(changed)

        def api(path):
            if path == "actions/runs/789":
                return self.run
            if path == "pulls/7":
                return pr
            if path == "branches/main":
                return {"protected": True}
            raise AssertionError(path)

        def pages(path, key=None):
            return reviews or [] if path.endswith("/reviews") else [pr]

        with patch.dict(m.os.environ, env, clear=True), \
             patch.object(m.a, "current_main", return_value=self.main), \
             patch.object(m.a.n, "out", side_effect=lambda *args: (
                 self.main if args == ("rev-parse", "HEAD") else self.head + " " + self.main)), \
             patch.object(m.a, "api", side_effect=api), \
             patch.object(m.a, "pages", side_effect=pages), \
             patch.object(m.a, "ci_run", return_value=self.run), \
             patch.object(m, "verified_ci", return_value=("789", "1")), \
             patch.object(m.a, "verify", side_effect=source_error) as verify, \
             patch.object(m.a, "gh", return_value=json.dumps(
                 {"merged": True, "sha": self.merged})) as merge:
            try:
                m.admit("789", "1")
            finally:
                self.merge = merge
                self.verify = verify

    def test_protected_merge_uses_exact_sha_and_readback(self):
        self.run_admission()
        self.assertIn("sha=" + self.head, self.merge.call_args.args)
        self.assertEqual(self.verify.call_count, 2)
        self.assertEqual(self.verify.call_args.kwargs["expected_merge"], self.merged)

    def test_unverified_or_unclean_proposal_is_not_merged(self):
        for changed in ({"mergeable_state": "blocked"},
                        {"base": {"sha": "d" * 40}}):
            with self.subTest(changed=changed):
                with self.assertRaises(RuntimeError):
                    self.run_admission(changed=changed)
                self.merge.assert_not_called()
        self.run_admission(changed={"head": {"sha": "d" * 40, "ref": self.ref}})
        self.merge.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "bad source"):
            self.run_admission(source_error=RuntimeError("bad source"))
        self.merge.assert_not_called()

    def test_requested_changes_are_respected(self):
        reviews = [{"id": 1, "state": "CHANGES_REQUESTED",
                    "user": {"login": "reviewer", "type": "User"}}]
        with self.assertRaisesRegex(RuntimeError, "AUTOMATED_REVIEW_VETO"):
            self.run_admission(reviews=reviews)
        self.merge.assert_not_called()

    def test_postmerge_readback_requires_ci_without_human_review(self):
        pr = copy.deepcopy(self.pr)
        pr.update(state="closed", merged=True, merge_commit_sha=self.merged)
        pr["user"] = {"login": "producer"}
        pr["base"].update(ref="main", repo={"full_name": m.a.n.REPO})
        pr["head"]["repo"] = {"full_name": m.a.n.REPO}
        row = {"proposal_sha": self.head}
        with patch.object(m.a, "current_main", return_value=self.main), \
             patch.object(m.a, "api", return_value=pr), \
             patch.object(m.a, "pages", return_value=[]), \
             patch.object(m.a, "receipts", return_value={self.ref: row}), \
             patch.object(m.a.n, "git"), patch.object(m.a.n, "out", return_value=self.head), \
             patch.object(m.a, "validate", return_value={"evidence.json"}), \
             patch.object(m.a, "merged_readback") as readback, \
             patch.object(nimb_evidence_attestation, "attest", return_value=None), \
             patch.object(m, "verified_ci") as ci:
            m.a.verify("7", True, dispatch=False, expected_head=self.head,
                       expected_merge=self.merged)
            ci.assert_called_once_with(pr)
            readback.assert_called_once()
            ci.side_effect = RuntimeError("CI missing")
            with self.assertRaisesRegex(RuntimeError, "CI missing"):
                m.a.verify("7", True, dispatch=False)


    def closed_fixture(self):
        tested = "f" * 40
        tree = "e" * 40
        pr = copy.deepcopy(self.pr)
        pr.update(state="closed", merged=True, merge_commit_sha=self.merged,
                  merged_at="2027-01-02T06:49:46Z")
        pr["base"].update(ref="main", repo={"full_name": m.a.n.REPO})
        pr["head"]["repo"] = {"full_name": m.a.n.REPO}
        data = {**self.run, "pull_requests": [], "workflow_id": m.pr_ci.CI_WORKFLOW_ID,
                "path": m.pr_ci.CI_WORKFLOW_PATH}
        job = {**self.job, "completed_at": "2027-01-02T06:47:27Z",
               "steps": [{"name": "Run actions/checkout@v4", "status": "completed",
                          "conclusion": "success"}]}
        def line(value):
            return "2027-01-02T06:47:19.3151607Z " + value + "\n"
        log = "".join(map(line, [
            "##[group]Run actions/checkout@v4",
            "[command]/usr/bin/git -c protocol.version=2 fetch --no-tags --prune --no-recurse-submodules --depth=1 origin +" + tested + ":refs/remotes/pull/7/merge",
            "[command]/usr/bin/git checkout --progress --force refs/remotes/pull/7/merge",
            "[command]/usr/bin/git log -1 --format=%H", tested,
            "##[group]Run actions/setup-python@v5",
        ]))
        def obj(sha, parents):
            return {"sha": sha, "tree": {"sha": tree},
                    "parents": [{"sha": p} for p in parents]}
        objects = {
            "git/commits/" + tested: obj(tested, [self.main, self.head]),
            "git/commits/" + self.head: obj(self.head, [self.main]),
            "git/commits/" + self.merged: obj(self.merged, [self.main]),
            "branches/main": {"protected": True},
        }
        return pr, data, job, log, tested, objects

    def test_closed_ci_checkout_only_exact_pr_test_merge_and_published_tree(self):
        pr, data, job, log, tested, objects = self.closed_fixture()
        with patch.object(m.a, "pages", return_value=[job]), \
             patch.object(m.a, "job_log", return_value=log), \
             patch.object(m.a, "api", side_effect=lambda path: objects[path]), \
             patch.object(m.a, "current_main", return_value=self.merged), \
             patch.object(m.a, "ancestor", return_value=True):
            m.closed_ci_checkout(pr, data, job, "789", "1", self.main)
            objects["git/commits/" + tested]["parents"].reverse()
            with self.assertRaisesRegex(RuntimeError, "CONDUCTOR_CI_CLOSED_TREE"):
                m.closed_ci_checkout(pr, data, job, "789", "1", self.main)
            objects["git/commits/" + tested]["parents"].reverse()
            objects["git/commits/" + self.merged]["tree"]["sha"] = "d" * 40
            with self.assertRaisesRegex(RuntimeError, "CONDUCTOR_CI_CLOSED_TREE"):
                m.closed_ci_checkout(pr, data, job, "789", "1", self.main)

    def test_closed_checkout_log_rejects_wrong_pr_wrong_hash_and_test_output(self):
        _, _, _, log, tested, _ = self.closed_fixture()
        self.assertEqual(m.checkout_test_merge(log, "7"), tested)
        for bad in (log.replace("/pull/7/", "/pull/8/"),
                    log.replace(tested + "\n", "a" * 40 + "\n"),
                    log.replace("##[group]Run actions/checkout@v4", "##[group]Run fake"),
                    log + log, "2027-01-02T06:47:19Z " + tested):
            with self.subTest(bad=bad[:100]):
                with self.assertRaises(RuntimeError):
                    m.checkout_test_merge(bad, "7")

    def test_missing_live_links_uses_fallback_only_after_merge(self):
        pr, data, job, log, tested, objects = self.closed_fixture()
        with patch.object(m.a, "pages", return_value=[self.check]), \
             patch.object(m.a, "api", side_effect=[data, job]), \
             patch.object(m.a, "ci_run", return_value=data), \
             patch.object(m.a.n, "out", return_value=self.head + " " + self.main), \
             patch.object(m.pr_ci, "verify_ci_run") as live, \
             patch.object(m, "closed_ci_checkout") as closed:
            self.assertEqual(m.verified_ci(pr), ("789", "1"))
            live.assert_not_called()
            closed.assert_called_once_with(pr, data, job, "789", "1", self.main)
        for unmerged_pr, wrong_data in ((self.pr, data),
                                        (pr, {**data, "pull_requests": [{"number": 8}]}),
                                        (pr, {**data, "pull_requests": None})):
            with patch.object(m.a, "pages", return_value=[self.check]), \
                 patch.object(m.a, "api", return_value=wrong_data), \
                 patch.object(m.a, "ci_run", return_value=wrong_data), \
                 patch.object(m.a.n, "out", return_value=self.head + " " + self.main), \
                 patch.object(m.pr_ci, "verify_ci_run", side_effect=RuntimeError("CI_PR_ASSOCIATION")), \
                 patch.object(m, "closed_ci_checkout") as closed:
                with self.assertRaisesRegex(RuntimeError, "CI_PR_ASSOCIATION"):
                    m.verified_ci(unmerged_pr)
                closed.assert_not_called()

    def test_closed_recovery_requires_successful_original_job_and_scope(self):
        pr, data, job, log, tested, objects = self.closed_fixture()
        for bad_pr, bad_data in (({**pr, "state": "open"}, data),
                                ({**pr, "merged": False}, data),
                                (pr, {**data, "workflow_id": 1}),
                                (pr, {**data, "pull_requests": [{"number": 8}]})):
            with self.assertRaisesRegex(RuntimeError, "CONDUCTOR_CI_CLOSED_SCOPE"):
                m.closed_ci_checkout(bad_pr, bad_data, job, "789", "1", self.main)
        with patch.object(m.a, "pages", return_value=[]), \
             patch.object(m.a, "job_log") as read:
            with self.assertRaisesRegex(RuntimeError, "CONDUCTOR_CI_CLOSED_JOB"):
                m.closed_ci_checkout(pr, data, job, "789", "1", self.main)
            read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
