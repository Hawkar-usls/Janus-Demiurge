"""Negative controls for the protected publication decision; no training or writes."""
import copy
import json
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

if __name__ == "__main__":
    unittest.main()
