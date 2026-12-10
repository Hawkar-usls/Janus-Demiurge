import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import demiurge_mail_research_swarm as mail


class MailResearchKeyHoldTests(unittest.TestCase):
    def test_synthesis_never_invokes_provider(self):
        agent = {"id": "test", "track": "test", "focus": "test", "queries": ["check"]}
        for sources in ([], [{"status": "FETCHED", "url": "https://example.org",
                              "excerpt": "public source"}]):
            with self.subTest(sources=bool(sources)), patch.object(subprocess, "run") as provider:
                analysis, error = mail.model_analyze(agent, {"sources": sources})
                provider.assert_not_called()
                self.assertEqual(analysis["findings"], [])
                if sources:
                    self.assertEqual(error, "KEY_SCOUT_ROUTE_UNAVAILABLE")
                    self.assertIn("MODEL_INTERPRETATION_UNAVAILABLE", analysis["gaps"])

    def test_discovery_is_preserved_in_report(self):
        agent = {"id": "test", "track": "test", "focus": "test", "queries": []}
        discovery = {"sources": [{"status": "FETCHED", "url": "https://example.org",
                                  "excerpt": "public source"}]}
        with tempfile.TemporaryDirectory() as td, \
             patch.object(mail, "load_mission", return_value={"mission_id": "test"}), \
             patch.object(mail, "agent_map", return_value={"test": agent}), \
             patch.object(mail, "discover", return_value=discovery), \
             patch.object(subprocess, "run") as provider:
            path = Path(td) / "report.json"
            mail.run_agent("test", path)
            report = json.loads(path.read_text())
            self.assertEqual(report["discovery"], discovery)
            self.assertEqual(report["model_error"], "KEY_SCOUT_ROUTE_UNAVAILABLE")
            provider.assert_not_called()

    def test_workflow_does_not_authorize_copilot(self):
        workflow = (Path(__file__).resolve().parents[1] /
                    ".github/workflows/ha10-ascension-mail-research-swarm.yml").read_text()
        self.assertNotIn("copilot-requests: write", workflow)
        self.assertNotIn("npm install -g @github/copilot", workflow)


if __name__ == "__main__":
    unittest.main()
