import copy
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from janus_model.extensions import trump_research_cycle as trc
from tests.test_janus_trump_research_cycle import TrumpResearchCycleTests
from tools import janus_trump_research_admission as admission


class TrumpResearchAdmissionTests(unittest.TestCase):
    def setUp(self):
        fixture = TrumpResearchCycleTests()
        self.objective = fixture.objective()
        self.frontier = fixture.frontier()
        self.frontier.update({
            "candidate_count": len(self.frontier["candidates"]),
            "selection_hint":
                "RECENCY_FROM_REF_NAME_ONLY__NATIVE_RESEARCH_MAY_INSPECT__NO_AUTHORITY",
            "laws": admission.FRONTIER_LAWS,
        })
        self.frontier["observation_sha256"] = admission.digest(self.frontier)
        lineage = self.objective["active_lineage"]
        self.context = {
            "schema": "janus.trump.research_cycle.v2",
            "status": "READY_DEGRADED",
            "objective": {
                "objective_id": self.objective["objective_id"],
                "objective_sha256": admission.digest(self.objective),
                "scientific_question": self.objective["scientific_question"],
                "optimization_goal": self.objective["optimization_goal"],
                "P_VS_NP": "OPEN",
            },
            "algorithmic_proof_ladder": copy.deepcopy(
                self.objective["algorithmic_proof_ladder"]),
            "fundamentum": {
                "repository": "Hawkar-usls/Janus-Fundamentum",
                "tracking_ref": lineage["tracking_ref"],
                "observed_commit": lineage["active_contract_commit"],
                "active_contract_commit": lineage["active_contract_commit"],
                "active_contract_path": lineage["active_contract_path"],
                "active_contract_head_match": True,
                "active_stage": lineage["active_stage"],
                "next_gate": lineage["next_gate"],
                "independent_frontier_observation": self.frontier,
            },
            "janus_self_compute_policy": copy.deepcopy(
                self.objective["janus_self_compute_policy"]),
            "authority": copy.deepcopy(admission.EXPECTED_AUTHORITY),
            "P_VS_NP": "OPEN",
        }
        self.context["context_sha256"] = admission.digest(self.context)
        self.wake = admission.expected_wake(self.context, self.frontier)
        self.source_sha = "a" * 40
        self.base_sha = self.source_sha
        self.receipt = {
            "schema": "janus.trump.research_persistence_receipt.v1",
            "status": "VALIDATED_RESEARCH_CONTEXT_PENDING_PROTECTED_ADMISSION",
            "producer_run": "123",
            "producer_attempt": "1",
            "source_sha": self.source_sha,
            "persist_base_sha": self.base_sha,
            "objective_sha256": admission.digest(self.objective),
            "context_sha256": self.context["context_sha256"],
            "frontier_observation_sha256": self.frontier["observation_sha256"],
            "authority": admission.RECEIPT_AUTHORITY,
        }
        self.receipt["receipt_sha256"] = admission.digest(self.receipt)

    def payload(self):
        admission.validate_payload(
            self.objective, self.context, self.frontier, self.wake, self.receipt,
            "123", "1", self.source_sha, self.base_sha)

    def reseal_context(self):
        self.context.pop("context_sha256", None)
        self.context["context_sha256"] = admission.digest(self.context)
        self.wake = admission.expected_wake(self.context, self.frontier)
        self.receipt["context_sha256"] = self.context["context_sha256"]
        self.reseal_receipt()

    def reseal_receipt(self):
        self.receipt.pop("receipt_sha256", None)
        self.receipt["receipt_sha256"] = admission.digest(self.receipt)

    def test_exact_context_frontier_receipt_and_wake_are_admissible(self):
        self.payload()

    def test_context_hash_and_promotion_authority_are_fail_closed(self):
        self.context["context_sha256"] = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "CONTEXT_DIGEST"):
            self.payload()

        self.setUp()
        self.context["authority"]["may_grant_runtime_promotion"] = True
        self.reseal_context()
        with self.assertRaisesRegex(RuntimeError, "CONTEXT_AUTHORITY"):
            self.payload()

    def test_frontier_authority_and_wake_must_match_exact_policy(self):
        self.frontier["authority"]["grants_runtime_promotion"] = True
        self.frontier.pop("observation_sha256")
        self.frontier["observation_sha256"] = admission.digest(self.frontier)
        self.context["fundamentum"]["independent_frontier_observation"] = self.frontier
        self.reseal_context()
        with self.assertRaisesRegex(RuntimeError, "FRONTIER_POLICY"):
            self.payload()

        self.setUp()
        self.wake["authority"]["runtime_promotion"] = True
        with self.assertRaisesRegex(RuntimeError, "WAKE_BINDING"):
            self.payload()

    def test_research_context_cannot_skip_network_or_change_objective(self):
        self.context["status"] = "READY_NETWORK_DISABLED_TEST"
        self.reseal_context()
        with self.assertRaisesRegex(RuntimeError, "CONTEXT_SCHEMA_OR_STATUS"):
            self.payload()

        self.setUp()
        self.context["algorithmic_proof_ladder"]["highest_verified_level"] = (
            "L4_WORST_CASE_POLYNOMIAL_UNIFORM_TRUMP_RESOLVER")
        self.reseal_context()
        with self.assertRaisesRegex(RuntimeError, "CONTEXT_OBJECTIVE_POLICY"):
            self.payload()

    def setUpGit(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        old = os.getcwd()
        self.addCleanup(os.chdir, old)
        os.chdir(tmp.name)
        self.repo = Path(tmp.name)
        subprocess.run(["git", "init", "-b", "main", "-q"], check=True)
        subprocess.run(["git", "config", "user.name", "test"], check=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], check=True)
        path = self.repo / admission.OBJECTIVE_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.objective, sort_keys=True), encoding="utf-8")
        self.git("add", admission.OBJECTIVE_PATH)
        self.git("commit", "-qm", "base objective")
        self.base = self.git("rev-parse", "HEAD")
        self.source_sha = self.base
        self.base_sha = self.base
        self.receipt["source_sha"] = self.base
        self.receipt["persist_base_sha"] = self.base
        self.reseal_receipt()

    def git(self, *args):
        return subprocess.check_output(["git", *args], stderr=subprocess.PIPE).decode().strip()

    def make_proposal(self, *, extra=False, symlink=False):
        run, attempt = "123", "1"
        branch = f"janus/trump-research/{run}-{attempt}"
        self.git("checkout", "-b", branch)
        files = {
            admission.CONTEXT_PATH: self.context,
            admission.FRONTIER_PATH: self.frontier,
            admission.WAKE_PATH: self.wake,
            admission.receipt_path(run, attempt): self.receipt,
        }
        for path, obj in files.items():
            target = self.repo / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if symlink and path == admission.CONTEXT_PATH:
                target.symlink_to("untracked-payload.json")
            else:
                target.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")
        if extra:
            target = self.repo / "janus_model/state/extra.json"
            target.write_text("{}", encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-qm", "research receipt")
        head = self.git("rev-parse", "HEAD")
        pr = {
            "number": 7,
            "state": "open",
            "draft": False,
            "base": {"ref": "main", "sha": self.base,
                     "repo": {"full_name": admission.REPO}},
            "head": {"ref": branch, "sha": head,
                     "repo": {"full_name": admission.REPO}},
        }
        return pr, head

    def producer_receipt(self, pr, head):
        run, attempt = "123", "1"
        receipt = self.receipt
        return {
            "schema": "janus.trump.research_producer_receipt.v1",
            "producer_run": run,
            "producer_attempt": attempt,
            "source_sha": self.source_sha,
            "persist_base_sha": self.base_sha,
            "branch": pr["head"]["ref"],
            "proposal_sha": head,
            "tree_sha": self.git("rev-parse", head + "^{tree}"),
            "objective_sha256": admission.digest(self.objective),
            "context_sha256": self.context["context_sha256"],
            "frontier_observation_sha256": self.frontier["observation_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
        }

    def test_proposal_requires_exact_allowed_paths_and_direct_current_base(self):
        self.setUpGit()
        pr, head = self.make_proposal()
        source = {"head_branch": "main", "head_sha": self.base}
        result = admission.verify_proposal(
            pr, source, self.producer_receipt(pr, head), self.base)
        self.assertEqual(result["head"], head)

    def test_unchanged_frontier_may_be_reused_from_current_main(self):
        self.setUpGit()
        frontier_path = self.repo / admission.FRONTIER_PATH
        frontier_path.parent.mkdir(parents=True, exist_ok=True)
        frontier_path.write_text(json.dumps(self.frontier, sort_keys=True),
                                 encoding="utf-8")
        self.git("add", admission.FRONTIER_PATH)
        self.git("commit", "-qm", "publish identical frontier")
        self.base = self.git("rev-parse", "HEAD")
        self.source_sha = self.base
        self.base_sha = self.base
        self.receipt["source_sha"] = self.base
        self.receipt["persist_base_sha"] = self.base
        self.reseal_receipt()
        pr, head = self.make_proposal()
        source = {"head_branch": "main", "head_sha": self.base}
        result = admission.verify_proposal(
            pr, source, self.producer_receipt(pr, head), self.base)
        self.assertNotIn(admission.FRONTIER_PATH, result["paths"])
        self.assertEqual(result["frontier"], self.frontier)

    def test_proposal_rejects_extra_path_and_symlink(self):
        self.setUpGit()
        pr, _ = self.make_proposal(extra=True)
        source = {"head_branch": "main", "head_sha": self.base}
        producer = self.producer_receipt(pr, pr["head"]["sha"])
        with self.assertRaisesRegex(RuntimeError, "PROPOSAL_PATHS"):
            admission.verify_proposal(pr, source, producer, self.base)

        self.setUpGit()
        pr, _ = self.make_proposal(symlink=True)
        source = {"head_branch": "main", "head_sha": self.base}
        producer = self.producer_receipt(pr, pr["head"]["sha"])
        with self.assertRaisesRegex(RuntimeError, "PAYLOAD_FILE_MODE"):
            admission.verify_proposal(pr, source, producer, self.base)

    def test_proposal_rejects_moved_main(self):
        self.setUpGit()
        pr, _ = self.make_proposal()
        source = {"head_branch": "main", "head_sha": self.base}
        self.git("checkout", "main")
        changed = self.repo / "janus_model/state/other.json"
        changed.parent.mkdir(parents=True, exist_ok=True)
        changed.write_text("{}", encoding="utf-8")
        self.git("add", str(changed))
        self.git("commit", "-qm", "advance main")
        moved = self.git("rev-parse", "HEAD")
        pr["base"]["sha"] = moved
        with self.assertRaisesRegex(RuntimeError, "PROPOSAL_PARENT"):
            admission.verify_proposal(
                pr, source, self.producer_receipt(pr, pr["head"]["sha"]), moved)

    def test_source_receipt_is_bound_to_one_successful_producer_job(self):
        run, attempt = "123", "1"
        source = {"head_sha": self.source_sha}
        row = {
            "schema": "janus.trump.research_producer_receipt.v1",
            "producer_run": run,
            "producer_attempt": attempt,
            "source_sha": self.source_sha,
            "persist_base_sha": self.base_sha,
            "branch": f"janus/trump-research/{run}-{attempt}",
            "proposal_sha": "b" * 40,
            "tree_sha": "c" * 40,
            "objective_sha256": "d" * 64,
            "context_sha256": "e" * 64,
            "frontier_observation_sha256": "f" * 64,
            "receipt_sha256": "1" * 64,
        }
        job = {"id": 456, "run_id": 123, "run_attempt": 1,
               "head_sha": self.source_sha, "status": "completed",
               "conclusion": "success", "name": "trump-research"}
        log = "2027-01-01T00:00:00Z JANUS_TRUMP_RESEARCH_RECEIPT " + json.dumps(
            row, sort_keys=True, separators=(",", ":"))
        with mock.patch.object(
                admission, "api", return_value={"jobs": [job]}), \
             mock.patch.object(
                admission.nimb_review_admission, "job_log", return_value=log):
            self.assertEqual(
                admission.verify_source_receipt(run, attempt, source), row)
        with mock.patch.object(
                admission, "api", return_value={"jobs": [job]}), \
             mock.patch.object(
                admission.nimb_review_admission, "job_log",
                return_value=log + "\n" + log):
            with self.assertRaisesRegex(RuntimeError, "SOURCE_RECEIPT_COUNT"):
                admission.verify_source_receipt(run, attempt, source)

    def test_source_run_requires_exact_successful_trump_workflow(self):
        source = {
            "id": 123,
            "run_attempt": 1,
            "workflow_id": admission.TRUMP_WORKFLOW_ID,
            "path": admission.TRUMP_WORKFLOW_PATH,
            "status": "completed",
            "conclusion": "success",
            "event": "workflow_dispatch",
            "head_branch": "main",
            "head_sha": "a" * 40,
            "repository": {"full_name": admission.REPO},
            "head_repository": {"full_name": admission.REPO},
        }
        with mock.patch.object(admission, "api", return_value=source):
            self.assertEqual(admission.source_run_metadata("123", "1"), source)
        for key, value in (("conclusion", "failure"),
                           ("workflow_id", admission.CI_WORKFLOW_ID),
                           ("event", "pull_request"),
                           ("head_branch", "feature"),
                           ("head_repository", {"full_name": "fork/repo"})):
            with self.subTest(key=key), mock.patch.object(
                    admission, "api", return_value={**source, key: value}):
                with self.assertRaisesRegex(RuntimeError, "SOURCE_RUN_IDENTITY"):
                    admission.source_run_metadata("123", "1")

    def test_pagination_collects_all_review_pages(self):
        first = [{"number": index} for index in range(100)]
        second = [{"number": 100}]
        with mock.patch.object(admission, "api",
                               side_effect=[first, second]) as api:
            result = admission.pages("pulls/7/reviews")
        self.assertEqual(len(result), 101)
        self.assertEqual(api.call_args_list[0].args[0],
                         "pulls/7/reviews?per_page=100&page=1")
        self.assertEqual(api.call_args_list[1].args[0],
                         "pulls/7/reviews?per_page=100&page=2")

    def test_wait_tracks_exact_pull_request_rerun_attempt(self):
        branch = "janus/trump-research/123-1"
        head = "a" * 40
        base = "b" * 40
        associated = [{
            "number": 7,
            "head": {"ref": branch, "sha": head},
            "base": {"ref": "main", "sha": base},
        }]
        first = {
            "id": 789, "workflow_id": admission.CI_WORKFLOW_ID,
            "path": admission.CI_WORKFLOW_PATH, "event": "pull_request",
            "head_branch": branch, "head_sha": head, "run_attempt": 1,
            "status": "completed", "conclusion": "action_required",
            "repository": {"full_name": admission.REPO},
            "head_repository": {"full_name": admission.REPO},
            "pull_requests": associated,
        }
        rerunning = {**first, "run_attempt": 2, "status": "in_progress",
                     "conclusion": None}
        completed = {**rerunning, "status": "completed", "conclusion": "success"}
        responses = [first, rerunning, completed]
        clock = [0]

        def monotonic():
            value = clock[0]
            clock[0] += 2
            return value

        with mock.patch.object(admission, "api",
                               side_effect=lambda *args: responses.pop(0)), \
             mock.patch.object(admission.time, "monotonic",
                               side_effect=monotonic), \
             mock.patch.object(admission.time, "sleep") as sleep, \
             mock.patch.object(admission, "verify_ci_run") as verify:
            self.assertEqual(admission.wait_for_pr_ci(
                "789", "2", branch, head, "7", base,
                timeout_seconds=10, poll_seconds=1), ("789", "2"))
        self.assertEqual(sleep.call_count, 2)
        verify.assert_called_once_with("789", "2", branch, head, "7", base)

    def test_pull_request_ci_request_reruns_action_required_run(self):
        branch = "janus/trump-research/123-1"
        head = "a" * 40
        base = "b" * 40
        run = {
            "id": 789, "workflow_id": admission.CI_WORKFLOW_ID,
            "path": admission.CI_WORKFLOW_PATH, "event": "pull_request",
            "head_branch": branch, "head_sha": head, "run_attempt": 1,
            "status": "completed", "conclusion": "action_required",
            "repository": {"full_name": admission.REPO},
            "head_repository": {"full_name": admission.REPO},
            "pull_requests": [{
                "number": 7,
                "head": {"ref": branch, "sha": head},
                "base": {"ref": "main", "sha": base},
            }],
        }
        completed = {**run, "run_attempt": 2, "status": "completed",
                     "conclusion": "success"}
        clock = [0]

        def monotonic():
            value = clock[0]
            clock[0] += 2
            return value

        with mock.patch.object(admission, "pages", return_value=[run]), \
             mock.patch.object(admission, "api", side_effect=[run, completed]), \
             mock.patch.object(admission, "gh",
                               return_value=subprocess.CompletedProcess([], 0)) as gh, \
             mock.patch.object(admission.time, "monotonic",
                               side_effect=monotonic), \
             mock.patch.object(admission.time, "sleep"), \
             mock.patch.object(admission, "verify_ci_run") as verify:
            self.assertEqual(admission.request_pr_contract_ci(
                branch, head, "7", base), ("789", "2"))
        self.assertEqual(
            gh.call_args.args,
            ("api", "--method", "POST",
             f"repos/{admission.REPO}/actions/runs/789/rerun"))
        verify.assert_called_once_with("789", "2", branch, head, "7", base)

    def test_pull_request_ci_refuses_ambiguous_runs(self):
        branch = "janus/trump-research/123-1"
        head = "a" * 40
        rows = [{
            "id": run, "workflow_id": admission.CI_WORKFLOW_ID,
            "path": admission.CI_WORKFLOW_PATH, "event": "pull_request",
            "head_branch": branch, "head_sha": head,
        } for run in (789, 790)]
        with mock.patch.object(admission, "pages", return_value=rows):
            with self.assertRaisesRegex(RuntimeError, "PR_CI_RUN_COUNT"):
                admission.request_pr_contract_ci(branch, head, "7", "b" * 40)

    def test_pull_request_ci_identity_binds_exact_base_and_head(self):
        branch = "janus/trump-research/123-1"
        head = "a" * 40
        base = "b" * 40
        run = {
            "id": 789, "run_attempt": 2, "workflow_id": admission.CI_WORKFLOW_ID,
            "path": admission.CI_WORKFLOW_PATH, "event": "pull_request",
            "head_branch": branch, "head_sha": head,
            "repository": {"full_name": admission.REPO},
            "head_repository": {"full_name": admission.REPO},
            "pull_requests": [{
                "number": 7,
                "head": {"ref": branch, "sha": head},
                "base": {"ref": "main", "sha": base},
            }],
        }
        admission.verify_pr_ci_identity(run, "789", "2", branch, head, "7", base)
        with self.assertRaisesRegex(RuntimeError, "CI_PR_ASSOCIATION"):
            admission.verify_pr_ci_identity(
                run, "789", "2", branch, head, "7", "c" * 40)
        with self.assertRaisesRegex(RuntimeError, "CI_PR_ASSOCIATION"):
            admission.verify_pr_ci_identity(
                run, "789", "2", branch, head, "8", base)

    def test_source_workflow_waits_for_exact_ci_then_admits_inline(self):
        source_sha = "a" * 40
        head_sha = "b" * 40
        branch = "janus/trump-research/123-1"
        pr = {
            "number": 7, "state": "open",
            "base": {"sha": source_sha},
            "head": {"sha": head_sha, "ref": branch},
        }
        source = {"head_branch": "main", "head_sha": source_sha}
        response = subprocess.CompletedProcess([], 0, stdout=b"")
        with mock.patch.dict(os.environ, {
                "GITHUB_EVENT_NAME": "workflow_run",
                "GITHUB_RUN_ATTEMPT": "1",
        }, clear=True), \
             mock.patch.object(admission, "current_identity", return_value=source_sha), \
             mock.patch.object(admission, "source_run_metadata", return_value=source) as source_run, \
             mock.patch.object(admission, "find_pr", return_value=pr), \
             mock.patch.object(admission, "git", return_value="a" * 40 + "\trefs/heads/" + branch), \
             mock.patch.object(admission, "fetch_proposal") as fetch, \
             mock.patch.object(admission, "verify_source_receipt", return_value={}) as source_receipt, \
             mock.patch.object(admission, "verify_proposal", return_value={}) as proposal, \
             mock.patch.object(admission, "api", return_value=pr), \
             mock.patch.object(admission, "request_pr_contract_ci",
                               return_value=("987", "2")) as request_ci, \
             mock.patch.object(admission, "gh", return_value=response) as gh, \
             mock.patch.object(admission, "admit_after_ci") as admit:
            admission.process_source_run("123", "1")

        source_run.assert_called_once_with("123", "1")
        source_receipt.assert_called_once_with("123", "1", source)
        fetch.assert_called_once_with(pr)
        proposal.assert_called_once_with(pr, source, {}, source_sha)
        request_ci.assert_called_once_with(branch, head_sha, "7", source_sha)
        gh.assert_not_called()
        admit.assert_called_once_with("987", "2")

    def test_exact_ci_and_readback_allow_admission_without_human_approval(self):
        source_sha = "a" * 40
        head_sha = "b" * 40
        merge_sha = "c" * 40
        post_main = "d" * 40
        branch = "janus/trump-research/123-1"
        paths = {admission.CONTEXT_PATH, admission.FRONTIER_PATH,
                 admission.WAKE_PATH, admission.receipt_path("123", "1")}
        pr_association = {
            "number": 7,
            "head": {"ref": branch, "sha": head_sha},
            "base": {"ref": "main", "sha": source_sha},
        }
        pr = {
            "number": 7, "state": "open", "draft": False,
            "mergeable": True, "mergeable_state": "clean",
            "base": {"ref": "main", "sha": source_sha},
            "head": {"sha": head_sha, "ref": branch},
        }
        merged_pr = {
            **pr, "state": "closed", "merged": True,
            "merge_commit_sha": merge_sha,
        }
        ci_run = {"head_branch": branch, "head_sha": head_sha,
                  "pull_requests": [pr_association]}
        calls = []

        def api(path):
            calls.append(path)
            if path == "actions/runs/789":
                return ci_run
            if path == "pulls/7":
                return pr if sum(item == "pulls/7" for item in calls) < 3 else merged_pr
            raise AssertionError(path)

        merge_response = subprocess.CompletedProcess(
            [], 0, stdout=json.dumps({"merged": True, "sha": merge_sha}).encode())
        dispatch_response = subprocess.CompletedProcess([], 0, stdout=b"")
        git = lambda *args: f"{merge_sha} {source_sha}"
        payload = {"head": head_sha, "paths": paths}
        readback = {
            admission.OBJECTIVE_PATH: self.objective,
            admission.CONTEXT_PATH: self.context,
            admission.FRONTIER_PATH: self.frontier,
            admission.WAKE_PATH: self.wake,
            admission.receipt_path("123", "1"): self.receipt,
        }

        with mock.patch.dict(os.environ, {
                "GITHUB_EVENT_NAME": "workflow_run",
                "GITHUB_RUN_ATTEMPT": "1",
        }, clear=True), \
             mock.patch.object(admission, "current_identity", return_value=source_sha), \
             mock.patch.object(admission, "current_main",
                               side_effect=[source_sha, source_sha, post_main]), \
             mock.patch.object(admission, "api", side_effect=api), \
             mock.patch.object(admission, "source_run_metadata",
                               return_value={"head_sha": source_sha}), \
             mock.patch.object(admission, "verify_source_receipt", return_value={}), \
             mock.patch.object(admission, "verify_ci_run", return_value={}) as ci, \
             mock.patch.object(admission, "find_pr", return_value=pr), \
             mock.patch.object(admission, "fetch_proposal"), \
             mock.patch.object(admission, "verify_proposal", return_value=payload), \
             mock.patch.object(admission, "pages", return_value=[]), \
             mock.patch.object(admission, "git", side_effect=git), \
             mock.patch.object(admission, "git_bytes", return_value=b"exact payload"), \
             mock.patch.object(admission, "read_json",
                               side_effect=lambda commit, path: readback[path]), \
             mock.patch.object(admission, "changed_paths", return_value=paths), \
             mock.patch.object(admission, "ancestor", return_value=True), \
             mock.patch.object(admission, "validate_payload") as validate, \
             mock.patch.object(admission, "gh",
                               side_effect=[merge_response, dispatch_response]) as gh:
            admission.admit_after_ci("789", "1")

        self.assertEqual(ci.call_count, 2)
        self.assertEqual(validate.call_count, 1)
        self.assertIn("sha=" + head_sha, gh.call_args_list[0].args)
        self.assertIn("janus-native-model.yml", gh.call_args_list[1].args)
        self.assertIn("force_train=false", gh.call_args_list[1].args)

    def test_requested_changes_veto_automatic_admission(self):
        reviews = [{
            "id": 1,
            "state": "CHANGES_REQUESTED",
            "user": {"login": "maintainer", "type": "User"},
        }]
        with self.assertRaisesRegex(RuntimeError, "REVIEW_REQUESTED_CHANGES"):
            admission.review_veto(reviews)
        admission.review_veto([])


if __name__ == "__main__":
    unittest.main()
