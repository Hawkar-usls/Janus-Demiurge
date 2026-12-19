"""Repository-wide negative tests for external AI calls crossing the original KEY boundary."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


class ExternalAIKeyBoundaryTests(unittest.TestCase):
    def test_only_original_key_live_workflow_has_copilot_request_permission(self):
        offenders = []
        for path in WORKFLOWS.glob("*.y*ml"):
            if "copilot-requests: write" in path.read_text(encoding="utf-8"):
                offenders.append(path.relative_to(ROOT).as_posix())
        self.assertEqual(offenders, [".github/workflows/key-copilot-live-r12c.yml"])

    def test_scout_mail_beetle_and_keymaster_have_no_direct_copilot_cli(self):
        paths = [
            ".github/workflows/janus-demiurge-scout-swarm.yml",
            ".github/workflows/ha10-ascension-mail-research-swarm.yml",
            ".github/workflows/janus-beetle-director.yml",
            ".github/workflows/janus-keymaster-autonomous-forge.yml",
        ]
        for relative in paths:
            content = (ROOT / relative).read_text(encoding="utf-8")
            self.assertNotIn("copilot -p", content, relative)
            self.assertNotIn("npm install -g @github/copilot", content, relative)
            self.assertNotIn("copilot-requests: write", content, relative)

    def test_scout_mail_and_beetle_cannot_write_main(self):
        paths = [
            ".github/workflows/janus-demiurge-scout-swarm.yml",
            ".github/workflows/ha10-ascension-mail-research-swarm.yml",
            ".github/workflows/janus-beetle-director.yml",
        ]
        for relative in paths:
            content = (ROOT / relative).read_text(encoding="utf-8")
            self.assertNotIn("contents: write", content, relative)
            self.assertNotIn("git push origin HEAD:main", content, relative)
            self.assertIn("actions/upload-artifact", content, relative)

    def test_beetle_keeps_deterministic_desire_priorities_without_model_merge(self):
        content = (WORKFLOWS / "janus-beetle-director.yml").read_text(encoding="utf-8")
        self.assertIn("Build deterministic Scout + quota-free JANUS desire priorities", content)
        self.assertIn("beetle/LIVE_PRIORITIES.json", content)
        self.assertNotIn("model synthesis", content.lower())
        self.assertNotIn("copilot", content.lower())

    def test_keymaster_keeps_parallel_branch_and_disables_model_generation(self):
        content = (WORKFLOWS / "janus-keymaster-autonomous-forge.yml").read_text(encoding="utf-8")
        self.assertIn("janus/autonomous-keymaster-lockpick", content)
        self.assertIn("KEY_GATEWAY_NOT_INTEGRATED", content)
        self.assertNotIn("copilot -p", content)
        self.assertNotIn("copilot-requests: write", content)
        self.assertNotIn("git push origin HEAD:main", content)

    def test_original_key_live_path_is_scoped_one_shot_and_no_retry(self):
        workflow = (WORKFLOWS / "key-copilot-live-r12c.yml").read_text(encoding="utf-8")
        engine = (ROOT / "tools/key_copilot_live_r12c.py").read_text(encoding="utf-8")
        self.assertIn("python3 -m tools.key_copilot_live_r12c reserve", workflow)
        self.assertIn("python3 -m tools.key_copilot_live_r12c dispatch", workflow)
        self.assertIn("prepare_engineering_advice", engine)
        self.assertIn("require_scope", engine)
        self.assertIn('"max_cli_invocations":1', engine)
        self.assertIn('"no_retry":True', engine)
        self.assertIn("DURABLE_RESERVATION_READBACK", engine)


if __name__ == "__main__":
    unittest.main()
