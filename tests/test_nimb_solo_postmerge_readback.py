import unittest
from unittest.mock import patch
from tools import nimb_solo_postmerge_readback as readback

class PostMergeReadbackTests(unittest.TestCase):
    def setUp(self):
        self.pr = {"number": 1529, "merged": True, "state": "closed",
                   "merge_commit_sha": "c"*40,
                   "base": {"ref": "main", "repo": {"full_name": readback.a.n.REPO}},
                   "head": {"ref": "janus/nimb-review/research-spine/52637617517-1",
                            "sha": "a"*40, "repo": {"full_name": readback.a.n.REPO}}}
        self.paths = list(readback.a.n.SCOPES["research-spine"])

    def observe(self, **kwargs):
        args = {"merge_tree_sha": "b"*40, "changed_paths": self.paths,
                "source_verified": True}
        args.update(kwargs)
        return readback.observe(self.pr, "b"*40, **args)

    def test_readback_has_no_promotion_authority(self):
        record = self.observe()
        self.assertFalse(record["main_admitted"])
        self.assertFalse(record["promotion_authority"])

    def test_missing_proof_and_moved_main_hold(self):
        for changes in ({"source_verified": False}, {"merge_tree_sha": "d"*40}):
            with self.assertRaises(RuntimeError):
                self.observe(**changes)

    def test_added_missing_and_duplicate_paths_hold(self):
        for paths in (self.paths[:-1], self.paths + ["model.pt"],
                      self.paths + [self.paths[0]]):
            with self.assertRaises(RuntimeError):
                self.observe(changed_paths=paths)

    def test_wrong_repo_or_invalid_sha_holds(self):
        self.pr["head"]["sha"] = "invalid"
        with self.assertRaises(RuntimeError):
            self.observe()
        self.pr["head"]["sha"] = "a"*40
        self.pr["base"]["repo"]["full_name"] = "foreign/repo"
        with self.assertRaises(RuntimeError):
            self.observe()

    def test_discovery_from_exact_successful_push(self):
        candidate = {**self.pr, "merged_at": "2026-12-30T00:00:00Z"}
        with patch.object(readback.a, "ci_run", return_value={"head_sha": "c"*40}) as ci, \
                patch.object(readback.a, "pages", return_value=[candidate]):
            self.assertEqual(readback.discover_readback("10", "1"), ("1529", "c"*40))
            ci.assert_called_once_with("10", "1", "push")
        with patch.object(readback.a, "ci_run", return_value={"head_sha": "d"*40}), \
                patch.object(readback.a, "pages", return_value=[candidate]):
            self.assertIsNone(readback.discover_readback("10", "1"))
        with patch.object(readback.a, "ci_run", return_value={"head_sha": "c"*40}), \
                patch.object(readback.a, "pages", return_value=[candidate, candidate]):
            with self.assertRaises(RuntimeError):
                readback.discover_readback("10", "1")

    def test_unmerged_and_conductor_hold(self):
        for field, value in (("merged", False), ("state", "open")):
            old = self.pr[field]
            self.pr[field] = value
            with self.assertRaises(RuntimeError):
                self.observe()
            self.pr[field] = old
        self.pr["head"]["ref"] = "janus/nimb-review/conductor/52637103613-1"
        with self.assertRaises(RuntimeError):
            self.observe()

if __name__ == "__main__":
    unittest.main()
