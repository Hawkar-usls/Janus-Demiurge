import unittest
import os
import base64
import hashlib
from unittest.mock import patch
from types import SimpleNamespace
from tools.conductor_bell_cross_repo import execute_one

RAW = bytes([110,97,109,101,58,32,83,97,102,101,10,111,110,58,10,32,32,119,111,114,107,102,108,111,119,95,100,105,115,112,97,116,99,104,58,10])
BLOB = hashlib.sha1(b"blob " + str(len(RAW)).encode() + b"\\0" + RAW).hexdigest()\nENTRY = {"repo": "Hawkar-usls/Janus-Demiurge", "workflow": "safe.yml",
         "head_sha": "a"*40, "workflow_id": 10, "source_blob_sha": BLOB,
         "reason": "BELL_CLAIM_AND_CUSTODY_REQUIRED"}


def read(path):
    if path.endswith("/commits/main"):
        return {"sha": "a"*40}
    if "/contents/" in path:
        return {"encoding": "base64", "content": base64.b64encode(RAW).decode(), "sha": BLOB}
    if "/actions/workflows/safe.yml" in path:
        return {"id": 10, "state": "active", "path": ".github/workflows/safe.yml"}
    if "/runs?" in path:
        return {"total_count": 0}
    raise AssertionError(path)


class BellCrossRepoTest(unittest.TestCase):\n    def setUp(self):\n        self.env = patch.dict(os.environ, {"GITHUB_REPOSITORY": "Hawkar-usls/Janus-Demiurge", "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1", "JANUS_STOP": "false"})\n        self.env.start()\n\n    def tearDown(self):\n        self.env.stop()\n
    def test_default_no_authority(self):
        self.assertEqual(execute_one(ENTRY)["status"], "HOLD_NOT_AUTHORIZED")

    def test_stop_blocks(self):
        with patch.dict(os.environ, {"JANUS_STOP": "true"}):
            self.assertEqual(execute_one(ENTRY, authorized=True, read=read)["status"], "HOLD_JANUS_STOP")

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
