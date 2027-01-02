import unittest
from types import SimpleNamespace
from tools.conductor_bell_cross_repo import execute_one

ENTRY = {"repo": "Hawkar-usls/Janus-Demiurge", "workflow": "safe.yml",
         "head_sha": "a"*40, "workflow_id": 10, "source_blob_sha": "b"*40,
         "reason": "BELL_CLAIM_AND_CUSTODY_REQUIRED"}


def read(path):
    if path.endswith("/commits/main"):
        return {"sha": "a"*40}
    if "/runs?" in path:
        return {"total_count": 0}
    raise AssertionError(path)


class BellCrossRepoTest(unittest.TestCase):
    def test_default_no_authority(self):
        self.assertEqual(execute_one(ENTRY)["status"], "HOLD_NOT_AUTHORIZED")

    def test_active_blocks_before_claim(self):
        calls = []
        def active(path):
            return {"total_count": 1} if "status=in_progress" in path else read(path)
        def cmd(argv):
            calls.append(argv)
            return SimpleNamespace(returncode=0, stdout="")
        self.assertEqual(execute_one(ENTRY, authorized=True, read=active, command=cmd)["status"], "HOLD_ACTIVE_RUN")
        self.assertFalse(calls)

    def test_claim_failure_no_dispatch(self):
        calls = []
        def cmd(argv):
            calls.append(argv)
            return SimpleNamespace(returncode=1, stdout="")
        r = execute_one(ENTRY, authorized=True, read=read, command=cmd)
        self.assertEqual(r["status"], "HOLD_CLAIM_EXISTS_OR_UNKNOWN")
        self.assertEqual(len(calls), 1)

    def test_success_does_not_fabricate_run_id(self):
        calls = []
        def cmd(argv):
            calls.append(argv)
            return SimpleNamespace(returncode=0, stdout="")
        r = execute_one(ENTRY, authorized=True, read=read, command=cmd)
        self.assertEqual(r["status"], "DISPATCH_ACCEPTED_RUN_ID_PENDING_INDEPENDENT_READBACK")
        self.assertIsNone(r["run_id"])
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
