import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.conductor_pending_experiment import SUCCESSORS, pending_experiment


class PendingExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.remote = root / "remote.git"
        self.repo = root / "work"
        subprocess.run(["git", "init", "--bare", "-q", str(self.remote)], check=True)
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        self.git("remote", "add", "origin", str(self.remote))
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("commit", "--allow-empty", "-qm", "base")
        self.directory = Path(SUCCESSORS) / ("a" * 16 + "-" + "b" * 16)

    def git(self, *args):
        return subprocess.run(
            ["git", *args], cwd=self.repo, check=True, capture_output=True
        )

    def stage(self, directory):
        path = self.repo / directory / "plan.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        self.git("add", str(directory))
        self.git("commit", "-qm", "partial staged evidence")
        self.git("push", "-q", "origin", "HEAD:refs/heads/janus/nimb-review/conductor/123-1")

    def test_partial_staged_evidence_blocks_exact_repeat(self):
        self.stage(self.directory)
        self.assertTrue(pending_experiment(self.directory, repo=self.repo))
        other = self.directory.with_name("a" * 16 + "-" + "c" * 16)
        self.assertIsNone(pending_experiment(other, repo=self.repo))

    def test_matches_identity_even_if_prior_plan_changes(self):
        prior = self.directory.with_name("c" * 16 + "-" + "b" * 16)
        self.stage(prior)
        self.assertTrue(pending_experiment(self.directory, repo=self.repo))

    def test_unavailable_remote_fails_closed(self):
        self.git("remote", "remove", "origin")
        with self.assertRaisesRegex(RuntimeError, "PENDING_EXPERIMENT_REVIEW_REFS_UNAVAILABLE"):
            pending_experiment(self.directory, repo=self.repo)

    def test_empty_review_namespace_allows_new_experiment(self):
        self.assertIsNone(pending_experiment(self.directory, repo=self.repo))


if __name__ == "__main__":
    unittest.main()
