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

if __name__ == "__main__":
    unittest.main()
