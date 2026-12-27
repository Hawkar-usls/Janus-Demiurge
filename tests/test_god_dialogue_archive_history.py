import base64
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from janus_model.god_dialogue_continuity import append, load_history
from tests.test_god_dialogue_evidence import fixture
from tools.god_dialogue_archive_history import (
    RAW_PATH, STRICT_GUARD, STRICT_SUCCEEDED, STRICT_SKIPPED,
    seed_from_git, strict_history_receipt,
)

class ArchiveHistoryTests(unittest.TestCase):
    def git(self, repo, *args):
        return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.STDOUT).decode().strip()

    def setup_repo(self, root):
        repo = root / "registry"
        repo.mkdir()
        self.git(repo, "init")
        self.git(repo, "config", "user.email", "test@example.invalid")
        self.git(repo, "config", "user.name", "Unit test")
        folder = repo / RAW_PATH
        ref, raw, run, portable, binding = fixture()
        _, record = append(ref, folder, raw, run, portable, binding)
        self.git(repo, "add", ".")
        self.git(repo, "commit", "-m", "unit prior")
        head = self.git(repo, "rev-parse", "HEAD")
        receipt = {"registry_head":head, "records":1, "record_sha256":record["record_sha256"],
                   "last_quality_status":record["quality"]["status"], "schema":"janus.god_dialogue.archive_readback.v1",
                   "status":"VERIFIED_HISTORY_READBACK", "raw_text_in_prompt":False, "eligible_for_training":False}
        return repo, folder, receipt

    def test_seed_pinned_bytes_and_append_second(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, folder, receipt = self.setup_repo(root)
            (repo / "elsewhere.txt").write_text("unrelated")
            self.git(repo, "add", ".")
            self.git(repo, "commit", "-m", "unrelated update")
            target = root / "out"
            observation = seed_from_git(repo, receipt, target)
            self.assertEqual(observation["prior_records"], 1)
            prior = next(folder.glob("*.json"))
            self.assertEqual((target / prior.name).read_bytes(), prior.read_bytes())
            ref, raw, run, portable, binding = fixture("124", "packed context\nJANUS: distinct output\n")
            _, record = append(ref, target, raw, run, portable, binding)
            self.assertEqual(record["sequence"], 2)
            self.assertEqual(record["previous_record_sha256"], receipt["record_sha256"])
            self.assertEqual(len(load_history(target)), 2)

    def test_changed_current_history_is_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, folder, receipt = self.setup_repo(root)
            ref, raw, run, portable, binding = fixture("124", "packed context\nJANUS: distinct output\n")
            append(ref, folder, raw, run, portable, binding)
            self.git(repo, "add", ".")
            self.git(repo, "commit", "-m", "journal advanced")
            with self.assertRaisesRegex(ValueError, "ARCHIVE_HISTORY_MOVED"):
                seed_from_git(repo, receipt, root / "out")

    def test_invalid_history_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo, folder, receipt = self.setup_repo(root)
            receipt["record_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "ARCHIVE_PINNED_HISTORY_RECEIPT_MISMATCH"):
                seed_from_git(repo, receipt, root / "out")

    def test_strict_provenance_and_no_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, folder, receipt = self.setup_repo(Path(tmp))
            binding = {"strict_history_readback_base64":base64.b64encode(json.dumps(receipt).encode()).decode(),
                       "strict_prompt_receipt_base64":"test-only"}
            steps = {n:"success" for n in STRICT_SUCCEEDED}
            steps.update({n:"skipped" for n in STRICT_SKIPPED})
            def jobs():
                return {"jobs":[{"name":"native", "conclusion":"success",
                                 "steps":[{"name":n,"conclusion":v} for n,v in steps.items()]}]}
            self.assertEqual(strict_history_receipt(binding, jobs()), receipt)
            steps["Train native candidate"] = "success"
            with self.assertRaisesRegex(ValueError, "ARCHIVE_STRICT_EXECUTION_NOT_PROVEN"):
                strict_history_receipt(binding, jobs())
            steps["Train native candidate"] = "skipped"
            with self.assertRaisesRegex(ValueError, "ARCHIVE_STRICT_EXECUTION_NOT_PROVEN"):
                strict_history_receipt({}, jobs())
            steps[STRICT_GUARD] = "skipped"
            self.assertIsNone(strict_history_receipt({"source_run_id":"51958034145"}, jobs()))
            with self.assertRaisesRegex(ValueError, "ARCHIVE_LEGACY_SOURCE_NOT_ALLOWED"):
                strict_history_receipt({"source_run_id":"52043144114"}, jobs())

if __name__ == "__main__":
    unittest.main()
