"""Negative controls for the protected publication decision; no training or writes."""
import copy
import json
import os
import unittest
from unittest.mock import patch
from tools import nimb_solo_publication as gate

MAIN = "a" * 40
HEAD = "b" * 40
REPO = gate.a.n.REPO

class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.run = {"id": 42, "workflow_id": gate.WORKFLOW_ID, "path": gate.WORKFLOW_PATH,
                    "event": "workflow_dispatch", "head_branch": "main", "head_sha": MAIN,
                    "run_attempt": 1, "status": "completed", "conclusion": "success",
                    "repository": {"full_name": REPO}, "head_repository": {"full_name": REPO}}
        self.job = {"id": 51, "run_id": 42, "run_attempt": 1, "head_sha": MAIN,
                    "name": "trusted-main-attestation", "status": "completed", "conclusion": "success"}
        self.row = {"pr": 12, "base_sha": MAIN, "head_sha": HEAD, "verifier_sha": MAIN,
                    "status": "INDEPENDENT_CI_ATTESTED_NO_MERGE_AUTHORITY",
                    "main_admitted": False, "promotion_authority": False}
        self.branch = {"protected": True, "commit": {"sha": MAIN}}
        self.policy = {"required_status_checks": {"strict": True,
                        "checks": [{"context": "hereditary-contract", "app_id": 15368}]},
                       "required_pull_request_reviews": {"required_approving_review_count": 0,
                           "require_code_owner_reviews": False, "require_last_push_approval": False},
                       "enforce_admins": {"enabled": True}, "allow_force_pushes": {"enabled": False},
                       "allow_deletions": {"enabled": False}}

    def official(self, rows=None):
        lines = rows if rows is not None else ["2026-12-30T00:00:00Z NIMB_SOLO_CI_ATTESTATION " + json.dumps(self.row)]
        return gate.official_attestation("42", MAIN, "12", lambda p: self.run,
                                        lambda p,k: [self.job], lambda p: "\n".join(lines))

    def test_official_receipt(self):
        self.assertEqual(self.official(), (self.row, "51"))
        self.assertEqual(gate.digest(self.row), gate.digest(dict(reversed(list(self.row.items())))))

    def test_wrong_workflow_attempt_branch_or_unsuccessful_run(self):
        for key, value in (("workflow_id", 7), ("path", ".github/workflows/spoof.yml"),
                           ("event", "pull_request"), ("head_branch", "elsewhere"),
                           ("head_sha", HEAD), ("run_attempt", 2), ("conclusion", "failure")):
            old = self.run[key]
            self.run[key] = value
            with self.assertRaises(RuntimeError):
                self.official()
            self.run[key] = old

    def test_job_and_marker_fail_closed(self):
        for key, value in (("run_id", 43), ("run_attempt", 2), ("conclusion", "skipped"),
                           ("name", "negative-tests"), ("head_sha", HEAD)):
            old = self.job[key]
            self.job[key] = value
            with self.assertRaises(RuntimeError):
                self.official()
            self.job[key] = old
        marker = "NIMB_SOLO_CI_ATTESTATION " + json.dumps(self.row)
        for rows in ([], [marker, marker], ["echo " + json.dumps(self.row)]):
            with self.assertRaises(RuntimeError):
                self.official(rows)

    def test_receipt_replay_or_authority_escalation(self):
        for key, value in (("pr", 13), ("base_sha", HEAD), ("verifier_sha", HEAD),
                           ("status", "HOLD_PENDING_REVIEW"), ("main_admitted", True),
                           ("promotion_authority", True)):
            old = self.row[key]
            self.row[key] = value
            with self.assertRaises(RuntimeError):
                self.official()
            self.row[key] = old

    def protection(self, rules=None):
        return gate.protection_snapshot(lambda path: self.branch if path == "branches/main" else self.policy,
                                        lambda path: [] if rules is None else rules, MAIN)

    def test_decision_cannot_be_issued_when_receipt_or_policy_changes(self):
        observed = {**self.row, "source_run": "9", "source_attempt": "1"}
        pr = {"number": 12, "head": {"sha": HEAD}}
        first = {"policy_sha256": "d" * 64}
        with patch.object(gate, "official_attestation", return_value=(observed, "51")), \
                patch.object(gate, "fresh_attestation", return_value=(pr, {**observed, "head_sha": MAIN})), \
                patch.object(gate, "protection_snapshot", return_value=first), \
                patch.object(gate.ci, "publication_decision") as decide:
            with self.assertRaisesRegex(RuntimeError, "ATTESTATION_CHANGED"):
                gate.make_decision("12", "42", MAIN)
            decide.assert_not_called()
        with patch.object(gate, "official_attestation", return_value=(observed, "51")), \
                patch.object(gate, "fresh_attestation", return_value=(pr, observed)), \
                patch.object(gate, "protection_snapshot", side_effect=[first, {"policy_sha256": "e"*64}]), \
                patch.object(gate.a, "current_main", return_value=MAIN), \
                patch.object(gate.ci, "publication_decision") as decide:
            with self.assertRaisesRegex(RuntimeError, "POLICY_MOVED"):
                gate.make_decision("12", "42", MAIN)
            decide.assert_not_called()

    def test_exact_live_protection(self):
        receipt = self.protection()
        self.assertEqual(receipt["main_sha"], MAIN)
        self.assertTrue(receipt["enforce_admins"])

    def test_missing_protection_or_api_permissions(self):
        def deny(path):
            if path.endswith("/protection"):
                raise RuntimeError("NIMB_ADMISSION_HOLD:GITHUB_API:403")
            return self.branch
        with self.assertRaisesRegex(RuntimeError, "403"):
            gate.protection_snapshot(deny, lambda path: [], MAIN)
        self.branch["protected"] = False
        with self.assertRaises(RuntimeError):
            self.protection()

    def test_bypass_stale_untrusted_or_weaker_rules_hold(self):
        for key, value in (("enforce_admins", {"enabled": False}),
                           ("allow_force_pushes", {"enabled": True}),
                           ("allow_deletions", {"enabled": True}),
                           ("required_status_checks", {"strict": False, "checks": self.policy["required_status_checks"]["checks"]}),
                           ("required_status_checks", {"strict": True, "checks": [{"context": "hereditary-contract", "app_id": 1}]}),
                           ("required_pull_request_reviews", None)):
            old = self.policy[key]
            self.policy[key] = value
            with self.assertRaises(RuntimeError):
                self.protection()
            self.policy[key] = old
        with self.assertRaises(RuntimeError):
            self.protection([{"type": "unknown"}])
        self.branch["commit"]["sha"] = HEAD
        with self.assertRaises(RuntimeError):
            self.protection()

    def test_policy_token_is_separate_and_fixed_get_only(self):
        with patch.dict(os.environ, {"NIMB_POLICY_READ_TOKEN": ""}):
            with self.assertRaisesRegex(RuntimeError, "TOKEN_MISSING"):
                gate.policy_read(gate.POLICY_ENDPOINT)
        with patch.dict(os.environ, {"NIMB_POLICY_READ_TOKEN": "unit-test-not-a-real-token"}), \
                patch.object(gate, "build_opener") as opener:
            with self.assertRaisesRegex(RuntimeError, "POLICY_ENDPOINT"):
                gate.policy_read("pulls/12/merge")
            opener.assert_not_called()
            response = opener.return_value.open.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = b'{"enforce_admins":{"enabled":true}}'
            self.assertEqual(gate.policy_read(gate.POLICY_ENDPOINT),
                             {"enforce_admins": {"enabled": True}})
            request = opener.return_value.open.call_args.args[0]
            self.assertEqual(request.method, "GET")
            self.assertEqual(request.full_url, "https://api.github.com/repos/" + REPO
                             + "/branches/main/protection")

    def merged_data(self):
        source = {"source_sha": MAIN, "proposal_sha": HEAD, "run": "9", "attempt": "1"}
        attestation = {**self.row, "source_run": "9", "source_attempt": "1"}
        pr = {"number": 12, "state":"closed", "merged": True, "merged_at":"2026-12-30T02:00:00Z",
              "merge_commit_sha": "c"*40,
              "base":{"ref":"main","repo":{"full_name":REPO}},
              "head":{"ref":"janus/nimb-review/research-spine/9-1","sha":HEAD,"repo":{"full_name":REPO}}}
        job = {"id": 77, "completed_at": "2026-12-30T01:59:00Z"}
        decision = {"schema":"janus.nimb.protected_scope_decision.r1",
                    "status":"PREMERGE_SCOPE_AUTHORIZED_NO_MERGE",
                    "pr":12, "head_sha":HEAD, "base_sha":MAIN, "verifier_sha":MAIN,
                    "decision_run":"71", "source_run":"9", "source_attempt":"1",
                    "merge_performed":False, "main_admitted":False, "promotion_authority":False,
                    "training_authority":False, "attestation_job":"51", "attestation_run":"42",
                    "attestation_sha256":gate.digest(attestation),
                    "protection":{"branch":"main","main_sha":MAIN,"strict":True,"enforce_admins":True,
                                  "required_check":"hereditary-contract","required_check_app_id":15368,
                                  "ruleset_count":0,"policy_sha256":"d"*64}}
        return decision, attestation, pr, source, job

    def test_postmerge_decision_exact_binding_and_no_authority_escalation(self):
        decision, attestation, pr, source, job = self.merged_data()
        def bind():
            return gate.decision_binding(decision, attestation, pr, source, MAIN, "71", job, "51")
        self.assertEqual(bind()["kind"], "trusted-protected-publication")
        for key, value in (("pr",13), ("head_sha",MAIN), ("base_sha",HEAD),
                           ("main_admitted",True), ("training_authority",True), ("promotion_authority",True),
                           ("decision_run","99"), ("attestation_sha256","e"*64),
                           ("source_run","10")):
            old = decision[key]
            decision[key] = value
            with self.assertRaises(RuntimeError):
                bind()
            decision[key] = old
        decision["protection"]["enforce_admins"] = False
        with self.assertRaises(RuntimeError):
            bind()
        decision["protection"]["enforce_admins"] = True
        job["completed_at"] = "2026-12-30T02:01:00Z"
        with self.assertRaisesRegex(RuntimeError,"AFTER_MERGE"):
            bind()

    def test_postmerge_discovery_rejects_absent_proof_and_moved_base(self):
        decision, attestation, pr, source, job = self.merged_data()
        current = pr["merge_commit_sha"]
        branch = {"protected": True, "commit":{"sha":current},
                  "protection":{"required_status_checks":{"enforcement_level":"everyone",
                                "checks":[{"context":"hereditary-contract","app_id":15368}]}}}
        with patch.object(gate.a.n, "out", return_value=current+" "+MAIN+" "+HEAD), \
                patch.object(gate.a,"ancestor",return_value=True), \
                patch.object(gate.a,"api",return_value=branch), \
                patch.object(gate.a,"pages",return_value=[]):
            with self.assertRaisesRegex(RuntimeError,"MISSING_OR_AMBIGUOUS"):
                gate.admitted_after_merge(pr, source, current)
            branch["protection"]["required_status_checks"]["enforcement_level"]="non_admins"
            with self.assertRaisesRegex(RuntimeError,"POSTMERGE_PROTECTION"):
                gate.admitted_after_merge(pr, source, current)
        with patch.object(gate.a.n,"out",return_value=current+" "+HEAD):
            with self.assertRaisesRegex(RuntimeError,"MERGED_BASE_DRIFT"):
                gate.admitted_after_merge(pr, source, current)

    def test_postmerge_discovery_consumes_only_official_positive_receipt(self):
        decision, attestation, pr, source, job = self.merged_data()
        current = pr["merge_commit_sha"]
        branch = {"protected": True, "commit":{"sha":current},
                  "protection":{"required_status_checks":{"enforcement_level":"everyone",
                                "checks":[{"context":"hereditary-contract","app_id":15368}]}}}
        candidate = {**self.run, "id":71}
        job.update({"name":"protected-publication-decision","status":"completed","conclusion":"success",
                    "run_id":71,"run_attempt":1,"head_sha":MAIN})
        def api(path):
            return branch if path=="branches/main" else pr
        def pages(path,key=None):
            if "workflows/" in path: return [candidate]
            if path.endswith("/jobs"): return [job]
            return []
        with patch.object(gate.a.n,"out",return_value=current+" "+MAIN+" "+HEAD), \
                patch.object(gate.a,"ancestor",return_value=True), \
                patch.object(gate.a,"current_main",return_value=current), \
                patch.object(gate.a,"api",side_effect=api), \
                patch.object(gate.a,"pages",side_effect=pages), \
                patch.object(gate.a,"job_log",return_value="NIMB_SOLO_PUBLICATION_DECISION "+json.dumps(decision)), \
                patch.object(gate,"official_attestation",return_value=(attestation,"51")):
            self.assertEqual(gate.admitted_after_merge(pr,source,current)["decision_run"],"71")
            candidate["workflow_id"]=5
            with self.assertRaisesRegex(RuntimeError,"MISSING_OR_AMBIGUOUS"):
                gate.admitted_after_merge(pr,source,current)

if __name__ == "__main__":
    unittest.main()
