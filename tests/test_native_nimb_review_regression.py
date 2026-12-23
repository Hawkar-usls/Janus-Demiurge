"""Regression tests for Native witness NIMB staging status boundaries.

Execute the actual embedded workflow branch, with the external staging command
stubbed. No GitHub writes, model calls, or training.
"""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/janus-native-model.yml"


class NativeWitnessReviewBoundary(unittest.TestCase):
    def setUp(self):
        src = WORKFLOW.read_text()
        start = src.index('                  result=subprocess.run([sys.executable,"-m","tools.nimb_review_staging","native-witness",base,commit]')
        end = src.index('          print("R311M_CONTEXT_READBACK",count)', start)
        block = src[start:end]
        self.assertIn('raise SystemExit(0)', block)
        self.code = compile("\n".join(line[18:] for line in block.splitlines()), str(WORKFLOW), "exec")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def execute(self, rc, stdout):
        class FakeProcess:
            returncode = rc
            stderr = ""
        proc = FakeProcess()
        proc.stdout = stdout
        root = Path(self.tmp.name)
        def path_in_tmp(value):
            target = root / value
            target.parent.mkdir(parents=True, exist_ok=True)
            return target
        scope = {"sys": sys, "subprocess": subprocess, "json": json,
                 "Path": path_in_tmp, "base": "a"*40, "commit": "b"*40,
                 "run": "51305177899", "attempt": "1"}
        with patch.object(subprocess, "run", return_value=proc), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                exec(self.code, scope)
        return cm.exception.code, root / "runtime/native-witness-publication.json"

    def test_review_hold_is_non_promoting_and_not_training(self):
        receipt = {"status": "HOLD_PENDING_REVIEW", "main_admitted": False,
                   "promotion_authority": False, "run": "51305177899",
                   "attempt": "1", "source_sha": "a"*40, "proposal_sha": "b"*40, "tree_sha":"c"*40, "lane":"native-witness", "ref":"refs/heads/janus/nimb-review/native-witness/51305177899-1"}
        code, status_path = self.execute(0, "NIMB_REVIEW_RECEIPT " + json.dumps(receipt) + "\n")
        self.assertEqual(code, 0)
        status = json.loads(status_path.read_text())
        self.assertEqual(status["status"], "EVIDENCE_PENDING_REVIEW")
        self.assertEqual(status["training_status"], "NOT_ASSERTED")
        self.assertIs(status["main_readback"], False)
        self.assertIs(status["promotion_authority"], False)

    def test_actual_staging_failure_stays_failure(self):
        with self.assertRaisesRegex(AssertionError, "NIMB_REVIEW_RECEIPT_MISSING_OR_AMBIGUOUS"):
            self.execute(3, "")

    def test_unexpected_promotion_authority_fails_closed(self):
        receipt = {"status": "HOLD_PENDING_REVIEW", "main_admitted": True,
                   "promotion_authority": True, "run": "51305177899",
                   "attempt": "1", "source_sha": "a"*40, "proposal_sha": "b"*40}
        with self.assertRaises(AssertionError):
            self.execute(0, "NIMB_REVIEW_RECEIPT " + json.dumps(receipt) + "\n")


if __name__ == "__main__":
    unittest.main()
