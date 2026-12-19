"""Negative tests for the HA10 public-research KEY boundary."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from demiurge_mail_research_swarm import model_analyze


class MailResearchKeyBoundaryTests(unittest.TestCase):
    def test_public_sources_survive_but_model_findings_are_held(self):
        agent = {"id": "TEST", "track": "TEST", "focus": "test",
                 "queries": ["bounded query"]}
        discovery = {
            "sources": [
                {"status": "FETCHED", "url": "https://example.org/a",
                 "final_url": "https://example.org/a", "text_sha256": "a" * 64,
                 "excerpt": "source evidence"},
                {"status": "FETCH_FAILED", "url": "https://example.org/b"},
            ]
        }
        result, error = model_analyze(agent, discovery)
        self.assertEqual(error, "KEY_GATEWAY_NOT_INTEGRATED")
        self.assertEqual(result["findings"], [])
        self.assertIn("KEY_GATEWAY_NOT_INTEGRATED", result["gaps"])
        self.assertEqual(result["fetched_source_count"], 1)
        self.assertEqual(result["fetched_source_urls"], ["https://example.org/a"])

    def test_mail_workflow_has_no_provider_or_repository_write_authority(self):
        workflow = (ROOT / ".github/workflows/ha10-ascension-mail-research-swarm.yml").read_text()
        self.assertIn("permissions:", workflow)
        self.assertIn("contents: read", workflow)
        self.assertIn("tools/demiurge_mail_research_swarm.py", workflow)
        self.assertIn("actions/upload-artifact", workflow)
        self.assertNotIn("copilot-requests: write", workflow)
        self.assertNotIn("npm install -g @github/copilot", workflow)
        self.assertNotIn("GITHUB_TOKEN:", workflow)
        self.assertNotIn("contents: write", workflow)
        self.assertNotIn("git push origin HEAD", workflow)


if __name__ == "__main__":
    unittest.main()
