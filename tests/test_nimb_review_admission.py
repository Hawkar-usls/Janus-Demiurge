"""Infrastructure custody tests. No neural training data or promotion."""
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from tools import nimb_review_admission as a

def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.PIPE).decode().strip()

class Custody(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        old = os.getcwd()
        self.addCleanup(os.chdir, old)
        os.chdir(tmp.name)
        git("init", "-b", "main")
        git("config", "user.name", "CI")
        git("config", "user.email", "ci@example.invalid")
        self.state = "janus_model/state/JANUS_VERIFIED_OUTCOME_MEMORY.json"
        self.base = self.commit(self.state, "{}")
        self.head = self.commit(self.state, '{"version":1}')
        self.row = {
            "ref": "refs/heads/janus/nimb-review/outcome-learning/123-1",
            "source_sha": self.base, "proposal_sha": self.head,
            "tree_sha": git("rev-parse", "HEAD^{tree}"),
        }

    def commit(self, path, text):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        git("add", path)
        git("commit", "-m", path)
        return git("rev-parse", "HEAD")

    def test_valid_receipt_exact_merge(self):
        # A squash with the same parent and exact delta also qualifies.
        changes = a.validate(self.row, self.head)
        self.assertEqual(changes, {self.state})
        a.freshness(self.row, self.base, changes)
        a.merged_readback(self.row, self.head, self.head, changes)

    def test_research_spine_exact_scope_is_data_only(self):
        git("reset", "--hard", self.base)
        paths = set(a.n.SCOPES["research-spine"])
        for item in sorted(paths):
            p = Path(item)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}")
        git("add", ".")
        git("commit", "-m", "research context")
        head = git("rev-parse", "HEAD")
        row = {**self.row, "ref": "refs/heads/janus/nimb-review/research-spine/123-1",
               "proposal_sha": head, "tree_sha": git("rev-parse", "HEAD^{tree}")}
        self.assertEqual(a.validate(row, head), paths)
        a.freshness(row, self.base, paths)
        a.merged_readback(row, head, head, paths)
        git("reset", "--soft", self.base)
        weight = Path("janus_model/checkpoints/promoted.pt")
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_text("not a checkpoint")
        git("add", str(weight))
        git("commit", "-m", "foreign path")
        with self.assertRaisesRegex(RuntimeError, "SCOPE_HOLD"):
            a.validate({**row, "proposal_sha": git("rev-parse", "HEAD"),
                        "tree_sha": git("rev-parse", "HEAD^{tree}")}, git("rev-parse", "HEAD"))

    def test_native_observability_rejects_stale_checkpoint_or_counters(self):
        git("reset", "--hard", self.base)
        checkpoint = "janus_model/checkpoints/promoted.pt"
        state = "janus_model/state/JANUS_MODEL_STATE.json"
        self.commit(checkpoint, "infrastructure fixture")
        base = self.commit(state, "{}")
        path = "janus_model/state/JANUS_WEIGHT_TELEMETRY.json"
        head = self.commit(path, "{}")
        row = {**self.row, "ref": "refs/heads/janus/nimb-review/native-observability/123-1",
               "source_sha": base, "proposal_sha": head, "tree_sha": git("rev-parse", "HEAD^{tree}")}
        changed = a.validate(row, head)
        self.assertEqual(changed, {path})
        a.freshness(row, base, changed)
        git("reset", "--hard", base)
        for dependency in (checkpoint, state):
            moved = self.commit(dependency, "different")
            with self.assertRaisesRegex(RuntimeError, "OBSERVABILITY_CHECKPOINT_OR_STATE_MOVED"):
                a.freshness(row, moved, changed)
            git("reset", "--hard", base)

    def test_extra_path_rejected(self):
        git("reset", "--hard", self.base)
        Path(self.state).write_text('{"version":1}')
        Path("unrelated").write_text("extra")
        git("add", ".")
        git("commit", "-m", "extra")
        merge = git("rev-parse", "HEAD")
        with self.assertRaisesRegex(RuntimeError, "MERGE_EXTRA_PATHS"):
            a.merged_readback(self.row, merge, merge, {self.state})

    def test_stale_main_rejected(self):
        latest = self.commit(self.state, '{"version":2}')
        with self.assertRaisesRegex(RuntimeError, "MERGE_OR_MAIN_MISMATCH"):
            a.merged_readback(self.row, self.head, latest, {self.state})
        with self.assertRaisesRegex(RuntimeError, "STALE_PATH"):
            a.freshness(self.row, latest, {self.state})

    def test_foreign_scope_and_bad_tree_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "TREE"):
            a.validate({**self.row, "tree_sha": "b"*40}, self.head)
        git("reset", "--hard", self.base)
        other = self.commit("janus_model/checkpoints/promoted.pt", "not weights")
        with self.assertRaisesRegex(RuntimeError, "SCOPE_HOLD"):
            a.validate({**self.row, "proposal_sha": other,
                        "tree_sha": git("rev-parse", "HEAD^{tree}")}, other)

    def carrier(self, base, previous=None, mutate=None):
        """Local Git fixture: model protected-branch merge shape only."""
        git("checkout", "--detach", base)
        Path(self.state).write_text('{"version":1}')
        if mutate:
            mutate()
        git("add", ".")
        tree = git("write-tree")
        carrier = git("commit-tree", tree, "-p", previous or self.head, "-p", base,
                      "-m", "evidence carrier")
        git("reset", "--hard", base)
        return carrier

    def test_transport_exact_original_survives_canonical_updates(self):
        git("reset", "--hard", self.base)
        base1 = self.commit("unrelated-one", "v1")
        head1 = self.carrier(base1)
        git("checkout", "--detach", base1)
        base2 = self.commit("unrelated-two", "v2")
        head2 = self.carrier(base2, head1)
        changes = a.validate(self.row, base2)
        a.verify_transport(self.row, head1, base2, changes)
        a.verify_transport(self.row, head2, base2, changes)
        self.assertEqual(git("rev-parse", head2 + "^1^1"), self.head)
        a.freshness(self.row, base2, changes)
        # Squash merge is evaluated against the exact source payload as before.
        merged = git("commit-tree", git("rev-parse", head2 + "^{tree}"),
                     "-p", base2, "-m", "ordinary squash")
        a.merged_readback(self.row, merged, merged, changes)
        with self.assertRaisesRegex(RuntimeError, "TRANSPORT_CHAIN_LIMIT"):
            with patch.object(a, "MAX_TRANSPORT_MERGES", 1):
                a.verify_transport(self.row, head2, base2, changes)

    def test_transport_rejects_modified_payload_and_extra_path(self):
        git("reset", "--hard", self.base)
        base = self.commit("unrelated", "v1")
        changes = a.validate(self.row, base)
        tampered = self.carrier(base, mutate=lambda: Path(self.state).write_text('{"version":2}'))
        with self.assertRaisesRegex(RuntimeError, "TRANSPORT_PAYLOAD_MISMATCH"):
            a.verify_transport(self.row, tampered, base, changes)
        git("reset", "--hard", base)
        extra = self.carrier(base, mutate=lambda: Path("intrusion").write_text("x"))
        with self.assertRaisesRegex(RuntimeError, "TRANSPORT_EXTRA_PATHS"):
            a.verify_transport(self.row, extra, base, changes)
        git("reset", "--hard", base)
        original_tree = git("rev-parse", self.head + "^{tree}")
        rebased = git("commit-tree", original_tree, "-p", base, "-m", "invalid rebase")
        with self.assertRaisesRegex(RuntimeError, "TRANSPORT_PARENTS"):
            a.verify_transport(self.row, rebased, base, changes)

    def test_transport_rejects_noncanonical_and_stale_bases(self):
        git("reset", "--hard", self.base)
        canonical = self.commit("unrelated", "canonical")
        git("checkout", "--detach", self.base)
        foreign = self.commit("alien", "foreign")
        head = self.carrier(foreign)
        changes = a.validate(self.row, canonical)
        with self.assertRaisesRegex(RuntimeError, "TRANSPORT_CANONICAL_BASE"):
            a.verify_transport(self.row, head, canonical, changes)
        git("reset", "--hard", canonical)
        stale = self.commit(self.state, '{"version":3}')
        head = self.carrier(stale)
        with self.assertRaisesRegex(RuntimeError, "STALE_PATH"):
            a.verify_transport(self.row, head, stale, changes)

    def test_merge_on_unrelated_branch_rejected(self):
        git("reset", "--hard", self.base)
        alternate = self.commit("independent", "other")
        with self.assertRaisesRegex(RuntimeError, "MERGE_NOT_ON_MAIN"):
            a.merged_readback(self.row, self.head, alternate, {self.state})

class Admission(unittest.TestCase):
    def setUp(self):
        self.pr = {"user": {"login": "publisher"}, "head": {"sha": "a"*40}}
        self.review = {"id": 1, "state": "APPROVED", "commit_id": "a"*40,
                       "user": {"login": "reviewer", "type": "User"},
                       "author_association": "COLLABORATOR"}

    def test_independent_exact_review(self):
        self.assertTrue(a.approved(self.pr, [self.review]))
        self.assertFalse(a.approved(self.pr, []))
        self.assertFalse(a.approved(self.pr, [{**self.review, "commit_id": "b"*40}]))
        self.assertFalse(a.approved(self.pr, [{**self.review,
                         "user": {"login": "publisher", "type": "User"}}]))
        self.assertFalse(a.approved(self.pr, [{**self.review,
                         "user": {"login": "bot", "type": "Bot"}}]))
        self.assertFalse(a.approved(self.pr, [{**self.review, "author_association": "NONE"}]))

    def test_dismissal_and_requested_changes_hold(self):
        for state in ("DISMISSED", "CHANGES_REQUESTED"):
            self.assertFalse(a.approved(self.pr, [self.review, {**self.review, "state": state, "id": 2}]))
        other = {**self.review, "id": 2, "state": "CHANGES_REQUESTED",
                 "user": {"login": "other", "type": "User"}}
        self.assertFalse(a.approved(self.pr, [self.review, other]))

    def test_transport_identity_restricted_to_non_promoting_lanes(self):
        ref = "janus/nimb-transport/research-spine/123-1"
        self.assertEqual(a.review_identity(ref),
                         ("janus/nimb-review/research-spine/123-1", "research-spine", "123", "1", True))
        with self.assertRaisesRegex(RuntimeError, "TRANSPORT_LANE"):
            a.review_identity("janus/nimb-transport/outcome-learning/123-1")
        with self.assertRaisesRegex(RuntimeError, "LANE_OR_ATTEMPT"):
            a.review_identity("janus/nimb-transport/conductor/123-2")

    def test_identity_and_routes(self):
        for lane in ("native-training", "unknown"):
            with self.assertRaisesRegex(RuntimeError, "LANE_OR_ATTEMPT"):
                a.identity(f"janus/nimb-review/{lane}/123-1")
        with self.assertRaisesRegex(RuntimeError, "LANE_OR_ATTEMPT"):
            a.identity("janus/nimb-review/survive-r8-plan/123-2")
        self.assertEqual(a.route("survive-worker-SCOUT_DEMIHEAD_08-FIXED"), "janus-survive-r6c-mesh.yml")
        self.assertEqual(a.route("survive-comparison"), "janus-native-model.yml")
        self.assertEqual(a.route("outcome-learning"), "janus-native-model.yml")
        self.assertIsNone(a.route("native-training"))
        self.assertEqual(a.route("native-reservation"), "janus-native-model.yml")
        self.assertEqual(a.identity("janus/nimb-review/native-reservation/123-1"), ("native-reservation","123","1"))

    def test_research_spine_exact_producer_and_existing_wake_only(self):
        lane = "research-spine"
        ref = "janus/nimb-review/research-spine/123-1"
        source = ".github/workflows/janus-research-spine.yml"
        self.assertEqual(a.identity(ref), (lane, "123", "1"))
        self.assertEqual(a.SOURCE[lane], "janus-research-spine.yml")
        self.assertIsNone(a.route(lane))
        line = ("a"*40 + "\trefs/heads/" + ref + "\n").encode("ascii")
        with patch.object(a.n, "git", return_value=subprocess.CompletedProcess([], 0, line)):
            self.assertEqual(a.staged_refs("123", "1", source), {ref: "a"*40})
            with self.assertRaisesRegex(RuntimeError, "STAGED_REF_WORKFLOW"):
                a.staged_refs("123", "1", ".github/workflows/janus-native-model.yml")
        row = {"lane": lane, "ref": "refs/heads/" + ref,
               "status": "HOLD_PENDING_REVIEW", "run": "123", "attempt": "1",
               "main_admitted": False, "promotion_authority": False,
               "source_sha": "b"*40, "proposal_sha": "a"*40, "tree_sha": "c"*40}
        jobs = [{"id": 45, "conclusion": "failure"}]
        with patch.object(a, "source_run", return_value={"path": source}), \
             patch.object(a, "staged_refs", return_value={ref: "a"*40}), \
             patch.object(a, "pages", return_value=jobs), \
             patch.object(a, "job_log", return_value="NIMB_REVIEW_RECEIPT " + json.dumps(row)):
            self.assertEqual(a.receipts("123", "1", "b"*40, staged_only=True), {ref: row})
        with patch.object(a, "source_run", return_value={"path": source}), \
             patch.object(a, "staged_refs", return_value={ref: "a"*40}), \
             patch.object(a, "pages", return_value=jobs), \
             patch.object(a, "job_log", return_value="NIMB_REVIEW_RECEIPT " + json.dumps({**row, "promotion_authority": True})):
            with self.assertRaisesRegex(RuntimeError, "RECEIPT"):
                a.receipts("123", "1", "b"*40, staged_only=True)

    def test_native_observability_uses_existing_read_only_lane(self):
        lane = "native-observability"
        ref = "janus/nimb-review/native-observability/123-1"
        source = ".github/workflows/janus-native-observability.yml"
        self.assertEqual(a.identity(ref), (lane, "123", "1"))
        self.assertEqual(a.SOURCE[lane], "janus-native-observability.yml")
        self.assertIsNone(a.route(lane))
        line = ("a"*40 + "\trefs/heads/" + ref + "\n").encode("ascii")
        with patch.object(a.n, "git", return_value=subprocess.CompletedProcess([], 0, line)):
            self.assertEqual(a.staged_refs("123", "1", source), {ref: "a"*40})
            with self.assertRaisesRegex(RuntimeError, "STAGED_REF_WORKFLOW"):
                a.staged_refs("123", "1", ".github/workflows/janus-native-model.yml")

    def test_log_receipt_is_exact_marker(self):
        row = {"lane": "outcome-learning"}
        line = "2026-12-22T07:40:00Z NIMB_REVIEW_RECEIPT " + json.dumps(row)
        self.assertEqual(list(a.log_records(line)), [row])
        self.assertEqual(list(a.log_records("echo NIMB_REVIEW_RECEIPT not-json\n"
                         "prefix text " + line)), [])

    def test_job_log_retries_only_bounded_transient_reads(self):
        with patch.object(a, "download_job_log", side_effect=[
                RuntimeError("NIMB_ADMISSION_HOLD:GITHUB_API:404"),
                RuntimeError("NIMB_ADMISSION_HOLD:GITHUB_API:TIMEOUT"), "exact log"]) as api:
            with patch.object(a.time, "sleep") as sleep:
                self.assertEqual(a.job_log("123"), "exact log")
            self.assertEqual(api.call_count, 3)
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [5, 15])
            self.assertTrue(all(c.args == ("123",) for c in api.call_args_list))
        with patch.object(a, "download_job_log", side_effect=RuntimeError("NIMB_ADMISSION_HOLD:GITHUB_API:403")) as api:
            with patch.object(a.time, "sleep") as sleep:
                with self.assertRaisesRegex(RuntimeError, "GITHUB_API:403"):
                    a.job_log("123")
                sleep.assert_not_called()
            self.assertEqual(api.call_count, 1)
        with patch.object(a, "download_job_log", side_effect=RuntimeError("NIMB_ADMISSION_HOLD:GITHUB_API:404")) as api:
            with patch.object(a.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "JOB_LOG_UNAVAILABLE"):
                    a.job_log("123")
            self.assertEqual(api.call_count, 4)

    def test_job_log_redirect_never_forwards_github_token(self):
        class Response(io.BytesIO):
            status = 200
        source = f"https://api.github.com/repos/{a.n.REPO}/actions/jobs/123/logs"
        signed = "https://example.blob.core.windows.net/log?private=opaque"
        redirect = HTTPError(source, 302, "redirect", {"Location": signed}, io.BytesIO())
        with patch.dict(os.environ, {"GH_TOKEN": "fixture-token"}), \
             patch.object(a, "build_opener") as build:
            opener = build.return_value
            opener.open.side_effect = [redirect, Response(b"exact source receipt")]
            self.assertEqual(a.download_job_log("123"), "exact source receipt")
            first, second = [c.args[0] for c in opener.open.call_args_list]
            self.assertEqual(first.full_url, source)
            self.assertEqual(first.get_header("Authorization"), "Bearer fixture-token")
            self.assertEqual(second.full_url, signed)
            self.assertIsNone(second.get_header("Authorization"))
            self.assertEqual(opener.open.call_count, 2)

    def test_job_log_rejects_untrusted_redirect_and_redacts_transport_errors(self):
        source = f"https://api.github.com/repos/{a.n.REPO}/actions/jobs/123/logs"
        for url in ("http://example.blob.core.windows.net/log",
                    "https://example.blob.core.windows.net.attacker.invalid/log",
                    "https://user@example.blob.core.windows.net/log",
                    "https://example.blob.core.windows.net:8443/log",
                    "https://127.0.0.1/token"):
            self.assertFalse(a.signed_log_url(url))
            redirect = HTTPError(source, 302, "secret detail", {"Location": url}, io.BytesIO())
            with patch.dict(os.environ, {"GH_TOKEN": "fixture-token"}), \
                 patch.object(a, "build_opener") as build:
                build.return_value.open.side_effect = redirect
                with self.assertRaisesRegex(RuntimeError, r"^NIMB_ADMISSION_HOLD:LOG_REDIRECT$"):
                    a.download_job_log("123")
                self.assertEqual(build.return_value.open.call_count, 1)
        with patch.dict(os.environ, {"GH_TOKEN": "fixture-token"}), \
             patch.object(a, "build_opener") as build:
            build.return_value.open.side_effect = URLError("private signed URL detail")
            with self.assertRaisesRegex(RuntimeError, r"^NIMB_ADMISSION_HOLD:GITHUB_API:UNKNOWN$"):
                a.download_job_log("123")
            build.return_value.open.side_effect = HTTPError(source, 403, "private detail", {}, io.BytesIO())
            with self.assertRaisesRegex(RuntimeError, r"^NIMB_ADMISSION_HOLD:GITHUB_API:403$"):
                a.download_job_log("123")

    def test_api_diagnostic_does_not_expose_raw_error_or_retry_write(self):
        failure = subprocess.CompletedProcess([], 1, b"", b"gh: private redirect details (HTTP 403)")
        with patch.object(a.subprocess, "run", return_value=failure) as proc:
            with self.assertRaisesRegex(RuntimeError, r"^NIMB_ADMISSION_HOLD:GITHUB_API:403$"):
                a.gh("-X", "POST", "endpoint")
            self.assertEqual(proc.call_count, 1)

    def test_proposal_hold_reason_only_fixed_codes(self):
        self.assertEqual(a.proposal_hold_reason(RuntimeError("NIMB_ADMISSION_HOLD:GITHUB_API:403")),
                         "NIMB_ADMISSION_HOLD:GITHUB_API:403")
        self.assertEqual(a.proposal_hold_reason(RuntimeError("NIMB_ADMISSION_HOLD:STALE_PATH")),
                         "NIMB_ADMISSION_HOLD:STALE_PATH")
        self.assertEqual(a.proposal_hold_reason(RuntimeError("raw API body: private value")), "RUNTIME_ERROR")
        self.assertEqual(a.proposal_hold_reason(ValueError("private value")), "VALUE_ERROR")
        self.assertEqual(a.proposal_hold_reason(subprocess.TimeoutExpired("private", 1)), "TIMEOUT")

    def test_no_staged_ref_does_not_read_unneeded_logs(self):
        path = ".github/workflows/janus-survive-r8-admission.yml"
        with patch.object(a, "source_run", return_value={"path": path}), \
             patch.object(a, "staged_refs", return_value={}), \
             patch.object(a, "pages") as pages:
            self.assertEqual(a.receipts("123", "1", "b"*40, staged_only=True), {})
            pages.assert_not_called()
            pages.return_value = []
            self.assertEqual(a.receipts("123", "1", "b"*40), {})
            pages.assert_called_once()

    def test_staged_ref_is_not_a_receipt(self):
        path = ".github/workflows/janus-survive-r8-admission.yml"
        ref = "janus/nimb-review/survive-r8-plan/123-1"
        row = {"lane": "survive-r8-plan", "ref": "refs/heads/" + ref,
               "status": "HOLD_PENDING_REVIEW", "run": "123", "attempt": "1",
               "main_admitted": False, "promotion_authority": False,
               "source_sha": "b"*40, "proposal_sha": "a"*40, "tree_sha": "c"*40}
        jobs = [{"id": 45, "conclusion": "success"}]
        log = "NIMB_REVIEW_RECEIPT " + json.dumps(row)
        with patch.object(a, "source_run", return_value={"path": path}), \
             patch.object(a, "staged_refs", return_value={ref: "a"*40}), \
             patch.object(a, "pages", return_value=jobs):
            with patch.object(a, "job_log", return_value="no receipt"):
                with self.assertRaisesRegex(RuntimeError, "STAGED_RECEIPT_MISSING_OR_CHANGED"):
                    a.receipts("123", "1", "b"*40, staged_only=True)
            with patch.object(a, "job_log", return_value=log):
                self.assertEqual(a.receipts("123", "1", "b"*40, staged_only=True),
                                 {ref: row})
            with patch.object(a, "job_log", return_value=log), \
                 patch.object(a, "staged_refs", side_effect=[{ref: "a"*40}, {ref: "d"*40}]):
                with self.assertRaisesRegex(RuntimeError, "STAGED_REFS_CHANGED"):
                    a.receipts("123", "1", "b"*40, staged_only=True)

    def test_contract_ci_source_is_exact_canonical_and_successful(self):
        source = {"id": 123, "run_attempt": 1,
                  "path": ".github/workflows/hereditary-contract.yml",
                  "status": "completed", "conclusion": "success", "event": "push",
                  "head_branch": "main", "head_sha": "a"*40,
                  "repository": {"full_name": a.n.REPO},
                  "head_repository": {"full_name": a.n.REPO}}
        with patch.object(a, "current_main", return_value="b"*40), \
             patch.object(a, "ancestor", return_value=True):
            with patch.object(a, "api", return_value=source):
                self.assertEqual(a.ci_run("123", "1", "push"), source)
            for change in ({"event": "pull_request"}, {"conclusion": "failure"},
                           {"head_repository": {"full_name": "fork/repo"}},
                           {"path": ".github/workflows/other.yml"},
                           {"head_branch": "feature"}, {"run_attempt": 2}):
                with patch.object(a, "api", return_value={**source, **change}):
                    with self.assertRaises(RuntimeError):
                        a.ci_run("123", "1", "push")
            with patch.object(a, "api", return_value={**source, "run_attempt": 2}):
                with self.assertRaisesRegex(RuntimeError, "CI_MAIN_SOURCE"):
                    a.ci_run("123", "2", "push")
            branch = "janus/nimb-review/conductor/456-1"
            with patch.object(a, "api", return_value={**source, "event": "pull_request",
                                                      "head_branch": branch, "run_attempt": 2}):
                self.assertEqual(a.ci_run("123", "2", "pull_request")["head_branch"], branch)

    def test_ci_pr_scope_rejects_stale_head(self):
        ref = "janus/nimb-review/conductor/456-1"
        ci = {"head_sha": "a"*40, "head_branch": ref}
        pr = {"number": 1254, "state": "open", "head": {"ref": ref, "sha": "a"*40}}
        with patch.object(a, "ci_run", return_value=ci), patch.object(a, "verify") as verify:
            with patch.object(a, "pages", return_value=[{**pr, "head": {**pr["head"], "sha": "b"*40}}]):
                a.ci_verify("123", "1")
                verify.assert_not_called()
            with patch.object(a, "pages", return_value=[pr]):
                a.ci_verify("123", "1")
                verify.assert_called_once_with("1254", False, expected_head="a"*40)

    def test_ci_resume_only_exact_merged_commit(self):
        ref = "janus/nimb-review/conductor/456-1"
        ci = {"head_sha": "b"*40}
        base = {"ref": "main", "repo": {"full_name": a.n.REPO}}
        pr = {"number": 1254, "state": "closed", "merged_at": "2026-12-22",
              "head": {"ref": ref, "sha": "a"*40}, "base": base,
              "merge_commit_sha": "b"*40}
        with patch.object(a, "ci_run", return_value=ci), patch.object(a, "verify") as verify:
            for other in ({**pr, "merge_commit_sha": "c"*40},
                          {**pr, "merged_at": None},
                          {**pr, "base": {**base, "ref": "other"}},
                          {**pr, "head": {"ref": "repair/ordinary", "sha": "a"*40}}):
                with patch.object(a, "pages", return_value=[other]):
                    a.ci_resume("123", "1")
            verify.assert_not_called()
            with patch.object(a, "pages", return_value=[pr, pr]):
                with self.assertRaisesRegex(RuntimeError, "CI_MERGE_AMBIGUOUS"):
                    a.ci_resume("123", "1")
            with patch.object(a, "pages", return_value=[pr]):
                a.ci_resume("123", "1")
                verify.assert_called_once_with("1254", True, expected_head="a"*40,
                                               expected_merge="b"*40)

    def test_open_pr_provisional_merge_sha_not_publication_identity(self):
        pr = {"number": 1663, "state": "open", "draft": False,
              "merged": False, "merge_commit_sha": None,
              "head": {"sha": "a"*40, "ref": "janus/nimb-review/conductor/123-1",
                       "repo": {"full_name": a.n.REPO}},
              "base": {"sha": "b"*40, "ref": "main",
                       "repo": {"full_name": a.n.REPO}}}
        computed = {**pr, "merge_commit_sha": "c"*40}
        self.assertTrue(a.same_pr_identity(pr, computed, after_merge=False))
        self.assertTrue(a.same_pr_identity(computed, {**computed, "merge_commit_sha": "d"*40},
                                           after_merge=False))
        for changed in (
                {**computed, "number": 1664},
                {**computed, "head": {**pr["head"], "sha": "d"*40}},
                {**computed, "head": {**pr["head"], "ref": "other"}},
                {**computed, "head": {**pr["head"], "repo": {"full_name": "other/repo"}}},
                {**computed, "base": {**pr["base"], "sha": "d"*40}},
                {**computed, "base": {**pr["base"], "ref": "other"}},
                {**computed, "base": {**pr["base"], "repo": {"full_name": "other/repo"}}},
                {**computed, "draft": True},
                {**computed, "state": "closed"},
                {**computed, "merged": True}):
            self.assertFalse(a.same_pr_identity(pr, changed, after_merge=False))
        self.assertFalse(a.same_pr_identity(pr, computed, after_merge=True))

    def test_closed_pr_real_merge_commit_is_immutable(self):
        pr = {"number": 1663, "state": "closed", "draft": False,
              "merged": True, "merge_commit_sha": "c"*40,
              "head": {"sha": "a"*40, "ref": "janus/nimb-review/conductor/123-1",
                       "repo": {"full_name": a.n.REPO}},
              "base": {"sha": "b"*40, "ref": "main",
                       "repo": {"full_name": a.n.REPO}}}
        self.assertTrue(a.same_pr_identity(pr, {**pr}, after_merge=True))
        for changed in ({**pr, "merge_commit_sha": "d"*40},
                        {**pr, "merge_commit_sha": None},
                        {**pr, "merged": False},
                        {**pr, "state": "open"},
                        {**pr, "base": {**pr["base"], "sha": "d"*40}},
                        {**pr, "head": {**pr["head"], "sha": "d"*40}}):
            self.assertFalse(a.same_pr_identity(pr, changed, after_merge=True))
        self.assertFalse(a.same_pr_identity(pr, {**pr}, after_merge=False))
        self.assertFalse(a.same_pr_identity({**pr, "merge_commit_sha": None},
                                           {**pr, "merge_commit_sha": None}, after_merge=True))

    def test_scope_verification_checks_exact_ci_head_and_merge(self):
        pr = {"head": {"sha": "a"*40}, "merge_commit_sha": "b"*40}
        with patch.object(a, "current_main", return_value="c"*40), \
             patch.object(a, "api", return_value=pr):
            with self.assertRaisesRegex(RuntimeError, "CI_PR_HEAD"):
                a.verify("1254", False, expected_head="d"*40)
            with self.assertRaisesRegex(RuntimeError, "CI_PR_MERGE"):
                a.verify("1254", True, expected_head="a"*40, expected_merge="d"*40)

    def test_source_run_must_be_canonical(self):
        run = {"id": 123, "run_attempt": 1, "status": "completed", "head_branch": "main",
               "event": "workflow_dispatch", "repository": {"full_name": a.n.REPO},
               "head_repository": {"full_name": a.n.REPO}, "head_sha": "a"*40}
        with patch.object(a, "ancestor", return_value=True):
            with patch.object(a, "api", return_value=run):
                self.assertEqual(a.source_run("123", "1", "b"*40), run)
            for change in ({"head_branch": "test"}, {"event": "pull_request"}, {"run_attempt": 2},
                           {"head_repository": {"full_name": "foreign/repo"}}, {"status": "in_progress"}):
                with patch.object(a, "api", return_value={**run, **change}):
                    with self.assertRaisesRegex(RuntimeError, "SOURCE_RUN"):
                        a.source_run("123", "1", "b"*40)

if __name__ == "__main__":
    unittest.main()
