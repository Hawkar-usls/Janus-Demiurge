import copy
import unittest
from unittest.mock import patch
from tools import nimb_intake_verify_main as v


class TrustedMainVerifyTests(unittest.TestCase):
    def setUp(self):
        self.request = {"pr": 1265, "head": "a" * 40, "producer": "51129674643"}
        self.pr = {"number": 1265, "state": "open", "draft": False,
                   "head": {"repo": {"full_name": v.r.n.REPO},
                            "sha": "a" * 40,
                            "ref": "janus/nimb-intake-recovery/51129674643-1"},
                   "base": {"repo": {"full_name": v.r.n.REPO}, "ref": "main"}}

    def test_exact_binding(self):
        v.bind_pr(self.request, self.pr)

    def test_changed_head(self):
        self.pr["head"]["sha"] = "b" * 40
        with self.assertRaisesRegex(RuntimeError, "TRUSTED_PR_BINDING"):
            v.bind_pr(self.request, self.pr)

    def test_fork_wrong_base_or_closed(self):
        for path, value in [(("head", "repo", "full_name"), "other/repo"),
                            (("base", "ref"), "other"), (("state",), "closed"),
                            (("draft",), True), (("head", "ref"), "other")]:
            with self.subTest(path=path):
                pr = copy.deepcopy(self.pr)
                obj = pr
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                with self.assertRaisesRegex(RuntimeError, "TRUSTED_PR_BINDING"):
                    v.bind_pr(self.request, pr)

    def test_malformed_request(self):
        for field, value in [("pr", True), ("producer", "1; echo x"), ("head", "bad")]:
            with self.subTest(field=field):
                request = {**self.request, field: value}
                with self.assertRaisesRegex(RuntimeError, "TRUSTED_REQUEST"):
                    v.bind_pr(request, self.pr)

    @patch.object(v.r, "verify")
    def test_untrusted_events_cannot_verify(self, verify):
        env = {"GITHUB_ACTIONS": "true", "GITHUB_REPOSITORY": v.r.n.REPO,
               "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_EVENT_NAME": "pull_request",
               "GITHUB_WORKFLOW_REF": v.r.n.REPO + "/.github/workflows/nimb-intake-verify-main.yml@refs/heads/main"}
        for change in [{"GITHUB_EVENT_NAME": "pull_request"},
                       {"GITHUB_EVENT_NAME": "push", "GITHUB_REF": "refs/heads/other"},
                       {"GITHUB_EVENT_NAME": "push", "GITHUB_RUN_ATTEMPT": "2"},
                       {"GITHUB_EVENT_NAME": "push", "GITHUB_WORKFLOW_REF": "other"}]:
            with self.subTest(change=change), patch.dict(v.os.environ, {**env, **change}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "TRUSTED_MAIN_SCOPE"):
                    v.main()
        verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
