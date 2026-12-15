"""Offline Scout replay remains isolated from live state and model calls."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import demiurge_scout_swarm as swarm
from tools import demiurge_conductor as conductor


class ScoutProtocolReplayTests(unittest.TestCase):
    def test_roster_replay_and_duplicate_rejection(self):
        agents = swarm.load_manifest()["agents"]
        self.assertEqual(len(agents), 17)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            incoming = root / "incoming"
            with mock.patch.object(swarm, "call_copilot", side_effect=AssertionError("teacher")), \
                 mock.patch.object(swarm, "run", side_effect=AssertionError("network")), \
                 mock.patch.object(swarm, "load_previous_agent_state", side_effect=AssertionError("live state")):
                for agent in agents:
                    snapshot = {"target_repo": agent["target_repo"], "target_ref": agent["target_ref"],
                                "target_commit": "a" * 40}
                    swarm.run_agent(agent["id"], incoming / agent["id"] / "report.json",
                                    replay_snapshot=snapshot)
                swarm.consolidate(incoming, "fixture", "a" * 40, replay_output=root / "receipt")
            summary = json.loads((root / "receipt" / "SWARM_SUMMARY.json").read_text())
            self.assertEqual(summary["agents_received"], 17)
            self.assertEqual(set(summary["agent_ids"]), {a["id"] for a in agents})
            self.assertEqual(summary["agents_missing"], [])
            self.assertEqual(summary["status"], "HOLD_UPSTREAM_ADAPTER")
            self.assertEqual(summary["forecast_utility"], "HOLD_NO_REAL_OUTCOMES")
            self.assertFalse(summary["scientific_authority"])
            with mock.patch.object(conductor.subprocess, "run", side_effect=AssertionError("dispatch")):
                gate = conductor.inspect_scout_protocol_replay(summary, swarm.load_manifest())
            self.assertFalse(gate["dispatch_authority"])
            self.assertFalse(gate["replay_is_evidence"])
            with self.assertRaisesRegex(ValueError, "SCOUT_REPLAY_SUMMARY_INVALID"):
                conductor.inspect_scout_protocol_replay({**summary, "agent_ids": summary["agent_ids"][:-1]},
                                                         swarm.load_manifest())
            report = json.loads((incoming / agents[0]["id"] / "report.json").read_text())
            duplicate = incoming / "duplicate"
            duplicate.mkdir()
            (duplicate / "report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "DUPLICATE_AGENT_RECEIPT"):
                swarm.consolidate(incoming, "fixture", "a" * 40, replay_output=root / "receipt")
            with self.assertRaisesRegex(ValueError, "SCOUT_REPLAY_CANNOT_UPDATE_LIVE_STATE"):
                swarm.consolidate(incoming, "fixture", "a" * 40)

    def test_invalid_snapshot_and_live_output_rejected(self):
        agent = swarm.load_manifest()["agents"][0]
        snapshot = {"target_repo": agent["target_repo"], "target_ref": agent["target_ref"],
                    "target_commit": "a" * 40}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            with mock.patch.object(swarm, "call_copilot", side_effect=AssertionError("teacher")), \
                 mock.patch.object(swarm, "run", side_effect=AssertionError("network")):
                for invalid in ({**snapshot, "target_repo": "forged/repo"},
                                {**snapshot, "target_commit": "not-a-commit"},
                                {**snapshot, "snapshot_error": "bad"}):
                    with self.assertRaisesRegex(ValueError, "SCOUT_REPLAY_SNAPSHOT_INVALID"):
                        swarm.run_agent(agent["id"], path, replay_snapshot=invalid)
                with self.assertRaisesRegex(ValueError, "SCOUT_REPLAY_OUTPUT_MUST_BE_ISOLATED"):
                    swarm.run_agent(agent["id"], ROOT / "report.json", replay_snapshot=snapshot)
            self.assertFalse(path.exists())

    def test_missing_and_forged_reports(self):
        agent = swarm.load_manifest()["agents"][0]
        snapshot = {"target_repo": agent["target_repo"], "target_ref": agent["target_ref"],
                    "target_commit": "b" * 40}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "incoming" / "one" / "report.json"
            swarm.run_agent(agent["id"], path, replay_snapshot=snapshot)
            swarm.consolidate(root / "incoming", "fixture", "b" * 40, replay_output=root / "receipt")
            summary = json.loads((root / "receipt" / "SWARM_SUMMARY.json").read_text())
            self.assertEqual(summary["agents_received"], 1)
            self.assertEqual(len(summary["agents_missing"]), 16)
            report = json.loads(path.read_text())
            report["target"]["repository"] = "forged/repo"
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "AUTHORITY_OR_TARGET_MISMATCH"):
                swarm.consolidate(root / "incoming", "fixture", "b" * 40, replay_output=root / "receipt")
            report["agent_id"] = "FORGED_SCOUT"
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "SCOUT_REPLAY_UNKNOWN_AGENT"):
                swarm.consolidate(root / "incoming", "fixture", "b" * 40, replay_output=root / "receipt")
            path.write_text("{")
            with self.assertRaisesRegex(ValueError, "SCOUT_REPLAY_REPORT_INVALID"):
                swarm.consolidate(root / "incoming", "fixture", "b" * 40, replay_output=root / "receipt")


if __name__ == "__main__":
    unittest.main()
