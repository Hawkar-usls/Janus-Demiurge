"""Repository-wide negative guard for external AI egress authorization."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_WORKFLOW = ".github/workflows/key-copilot-live-r12c.yml"
ALLOWED_CLIENT = "tools/key_copilot_live_r12c.py"
PROVIDER_WORKFLOW_MARKERS = (
    "copilot-requests: write",
    "npm install -g @github/copilot",
    "copilot -p",
)
PROVIDER_CODE_MARKERS = (
    '["copilot", "-p"',
    "['copilot', '-p'",
    '["copilot","-p"',
    "['copilot','-p'",
)


class ExternalAIKeyBoundaryTests(unittest.TestCase):
    def test_only_original_key_workflow_may_request_copilot_egress(self):
        offenders = []
        for path in (ROOT / ".github/workflows").rglob("*.yml"):
            rel = path.relative_to(ROOT).as_posix()
            body = path.read_text(encoding="utf-8")
            if rel == ALLOWED_WORKFLOW:
                self.assertIn("tools.key_copilot_live_r12c", (ROOT / ALLOWED_CLIENT).read_text(encoding="utf-8"))
                self.assertIn("copilot-requests: write", body)
                continue
            for marker in PROVIDER_WORKFLOW_MARKERS:
                if marker in body:
                    offenders.append(f"{rel}: {marker}")
        self.assertEqual(offenders, [], "External AI workflow bypasses KEY: " + "; ".join(offenders))

    def test_only_key_client_may_launch_copilot_and_it_must_use_key_gate(self):
        offenders = []
        for path in (ROOT / "tools").rglob("*.py"):
            rel = path.relative_to(ROOT).as_posix()
            body = path.read_text(encoding="utf-8")
            if any(marker in body for marker in PROVIDER_CODE_MARKERS) and rel != ALLOWED_CLIENT:
                offenders.append(rel)
        self.assertEqual(offenders, [], "Direct Copilot clients outside KEY allowlist: " + ", ".join(offenders))
        client = (ROOT / ALLOWED_CLIENT).read_text(encoding="utf-8")
        for required in (
            "prepare_engineering_advice",
            "require_scope",
            "paid_budget",
            "max_cli_invocations",
            "no_retry",
            "OPERATOR_PROOF_EXPIRED",
        ):
            self.assertIn(required, client)
        self.assertIn('req(q["paid_budget"]==0', client)
        self.assertIn('"max_cli_invocations":1', client)
        self.assertIn('"no_retry":True', client)

    def test_key_live_workflow_is_one_shot_and_no_main_write(self):
        workflow = (ROOT / ALLOWED_WORKFLOW).read_text(encoding="utf-8")
        self.assertIn("permissions: {}", workflow)
        self.assertIn("copilot-requests: write", workflow)
        self.assertIn("run_attempt == 1", workflow)
        self.assertNotIn("contents: write", workflow.split("  live:", 1)[1])
        self.assertNotIn("git push", workflow)


if __name__ == "__main__":
    unittest.main()
