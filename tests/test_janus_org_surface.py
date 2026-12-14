import unittest
from unittest import mock

from janus_model.extensions import org_surface as osurf


class OrgSurfaceTests(unittest.TestCase):
    def test_all_discovered_public_repositories_are_bound_without_authority(self):
        repos = [
            {"full_name": "Hawkar-usls/A", "owner": {"login": "Hawkar-usls"}, "default_branch": "main", "clone_url": "https://github.com/Hawkar-usls/A.git", "archived": False, "fork": False, "size": 1},
            {"full_name": "Hawkar-usls/B", "owner": {"login": "Hawkar-usls"}, "default_branch": "master", "clone_url": "https://github.com/Hawkar-usls/B.git", "archived": False, "fork": False, "size": 2},
        ]

        def bind(repo, timeout):
            return {
                "repository": repo["full_name"],
                "visibility": "public",
                "default_branch": repo["default_branch"],
                "status": "BOUND_PUBLIC_READ_ONLY",
                "head_sha": "a" * 40,
                "training_inclusion": False,
                "authority": False,
                "source_execution": False,
            }

        with mock.patch.object(osurf, "discover_public_repositories", return_value=repos), mock.patch.object(osurf, "_bind_head", side_effect=bind):
            obj = osurf.build_org_surface(private_unmounted_count=3, baseline_inventory_total=5, workers=2)
        self.assertEqual(obj["status"], "READY_PUBLIC_ALL_BOUND_PRIVATE_UNMOUNTED")
        self.assertEqual(obj["public_discovered_count"], 2)
        self.assertEqual(obj["public_bound_count"], 2)
        self.assertEqual(obj["baseline_inventory"]["represented_minimum_now"], 5)
        self.assertFalse(obj["capabilities"]["cross_repository_write"])
        self.assertFalse(obj["firewalls"]["private_repository_names_may_be_published"])
        self.assertEqual(len(obj["surface_digest"]), 64)

    def test_cinema_exact_sha256_and_invalid_oid(self):
        import subprocess
        repo = {"full_name":"Hawkar-usls/Janus_Cinema","default_branch":"main"}
        for oid, branch, expected in [("a"*64,"main","BOUND_PUBLIC_READ_ONLY"),("a"*40,"main","BOUND_PUBLIC_READ_ONLY"),("g"*64,"main","UNBOUND_HEAD"),("a"*63,"main","UNBOUND_HEAD"),("a"*64,"other","UNBOUND_HEAD")]:
            with mock.patch.object(osurf.subprocess,"run",return_value=subprocess.CompletedProcess([],0,oid+"\trefs/heads/"+branch+"\n","")):
                result=osurf._bind_head(repo,12)
                self.assertEqual(result["status"],expected)
                self.assertEqual(result["head_sha"],oid if expected=="BOUND_PUBLIC_READ_ONLY" else None)

    def test_public_head_transport_fallback_requires_exact_branch_and_oid(self):
        import subprocess
        repo = {"full_name": "Hawkar-usls/clawdbot", "owner": {"login": "Hawkar-usls"},
                "private": False, "default_branch": "main"}
        for response, expected in [
            ({"name": "main", "commit": {"sha": "a"*40}}, "BOUND_PUBLIC_READ_ONLY"),
            ({"name": "other", "commit": {"sha": "a"*40}}, "UNAVAILABLE"),
            ({"name": "main", "commit": {"sha": "g"*40}}, "UNAVAILABLE"),
            ({"name": "main", "commit": None}, "UNAVAILABLE"),
        ]:
            with self.subTest(response=response), mock.patch.object(
                osurf.subprocess, "run", side_effect=subprocess.TimeoutExpired("git", 12)
            ), mock.patch.object(osurf, "_request_json", return_value=response) as api:
                result = osurf._bind_head(repo, 12)
                self.assertEqual(result["status"], expected)
                api.assert_called_once_with("https://api.github.com/repos/Hawkar-usls/clawdbot/branches/main", 12)
                if expected == "BOUND_PUBLIC_READ_ONLY":
                    self.assertEqual(result["head_sha"], "a"*40)
                    self.assertEqual(result["head_transport"], "GITHUB_BRANCH_API")
                    self.assertFalse(result["authority"])
                else:
                    self.assertIsNone(result["head_sha"])

    def test_fallback_never_uses_private_or_owner_mismatched_metadata(self):
        import subprocess
        for repo in [
            {"full_name": "Hawkar-usls/A", "owner": {"login": "Hawkar-usls"}, "private": True, "default_branch": "main"},
            {"full_name": "Other/A", "owner": {"login": "Hawkar-usls"}, "private": False, "default_branch": "main"},
        ]:
            with self.subTest(repo=repo), mock.patch.object(
                osurf.subprocess, "run", side_effect=subprocess.TimeoutExpired("git", 12)
            ), mock.patch.object(osurf, "_request_json") as api:
                result = osurf._bind_head(repo, 12)
                self.assertEqual(result["status"], "UNAVAILABLE")
                self.assertIsNone(result["head_sha"])
                api.assert_not_called()

    def test_unbound_public_repository_degrades_surface(self):
        repos = [{"full_name": "Hawkar-usls/A", "owner": {"login": "Hawkar-usls"}, "default_branch": "main"}]
        with mock.patch.object(osurf, "discover_public_repositories", return_value=repos), mock.patch.object(osurf, "_bind_head", return_value={"repository": "Hawkar-usls/A", "status": "UNBOUND_HEAD"}):
            obj = osurf.build_org_surface(workers=1)
        self.assertEqual(obj["status"], "DEGRADED")
        self.assertFalse(obj["all_public_repositories_bound"])


if __name__ == "__main__":
    unittest.main()
