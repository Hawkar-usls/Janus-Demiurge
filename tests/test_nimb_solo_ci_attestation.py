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
                   "base": {"ref": "main", "repo": {"full_name": gate.admission.n.REPO}},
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

    def test_unverified_main_or_head_sha_rejected(self):
        pr = copy.deepcopy(self.pr)
        pr["head"]["sha"] = "invalid"
        self.assert_hold(pr=pr)
        with self.assertRaises(RuntimeError):
            gate.check_attestation(self.pr, self.checks, "invalid", source_verified=True)

if __name__ == "__main__":
    unittest.main()
