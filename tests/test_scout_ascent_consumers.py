import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import demiurge_beetle_director as beetle
from tools import janus_git_life as life


class ScoutAscentConsumerTests(unittest.TestCase):
    def test_legacy_label_cannot_create_life_candidate(self):
        agent = {"agent_id": "A", "target": {"repository": "owner/repo", "ref": "main"},
                 "repository_snapshot": {"target_commit": "a" * 40}}
        status = {"agent_ascent_status": {"A": "ASCENDED_NEW_EVIDENCE"},
                  "agent_spiral_turns": {"A": 4}}
        self.assertEqual(life.collect_candidates(status, {"A": agent}, {}), [])

    def test_legacy_label_cannot_boost_beetle_priority(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            directives = root / "directives.json"
            status = root / "status.json"
            out = root / "out.json"
            directives.write_text(json.dumps({"base_priorities": {"x": 20},
                                              "agent_to_direction_boosts": {"A": ["x"]}}))
            status.write_text(json.dumps({"agent_ascent_status": {"A": "ASCENDED_NEW_EVIDENCE"}}))
            with patch.object(sys, "argv", ["director", "--directives", str(directives),
                                            "--status", str(status), "--out", str(out)]), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(beetle.main(), 0)
            result = json.loads(out.read_text())
            self.assertEqual(result["direction_priorities"]["x"], 20)
            self.assertEqual(result["reasons"], {})


if __name__ == "__main__":
    unittest.main()
