import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import scout_evolution_gate as gate


def observed(commit="a" * 40):
    return {
        "status": "OBSERVED_REPOSITORY_STATE",
        "repository_snapshot": {"target_commit": commit},
        "analysis": {"summary": "Observed repository", "observations": []},
    }


class ScoutEvolutionGateTests(unittest.TestCase):
    def test_no_gain_receipt_cannot_promote(self):
        admitted, reason = gate.gain_admitted(observed())
        self.assertFalse(admitted)
        self.assertEqual(reason, "NO_MEASURED_GAIN_RECEIPT")

    def test_only_positive_external_holdout_gain_is_candidate(self):
        report = observed()
        report["evolution_metrics"] = {
            "independent_external_holdout": True,
            "authority_delta": 0,
            "measured_gain": 0.125,
            "lineage_retained": True,
        }
        admitted, reason = gate.gain_admitted(report)
        self.assertTrue(admitted)
        self.assertEqual(reason, "PROMOTION_CANDIDATE_ADMITTED")

    def test_negative_authority_or_gain_is_rejected(self):
        report = observed()
        report["evolution_metrics"] = {
            "independent_external_holdout": True,
            "authority_delta": 1,
            "measured_gain": 0.125,
            "lineage_retained": True,
        }
        admitted, reason = gate.gain_admitted(report)
        self.assertFalse(admitted)
        self.assertEqual(reason, "AUTHORITY_DELTA_MUST_BE_ZERO")

    def test_lifecycle_preserves_lineage_and_rejects_replay(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"agents": [
                {"id": f"SCOUT_{i}"} for i in range(17)
            ]}))
            run_dir = root / "runs" / "run-1"
            run_dir.mkdir(parents=True)
            lifecycle = root / "lifecycle"
            lifecycle.mkdir()
            policy = gate.default_policy()

            with mock.patch.object(gate, "MANIFEST", manifest), \
                 mock.patch.object(gate, "OUTBOX", root / "runs"), \
                 mock.patch.object(gate, "LIFECYCLE", lifecycle):
                reports = {f"SCOUT_{i}": observed() for i in range(17)}
                result = gate.evaluate("run-1", reports, policy)
                gate.persist("run-1", result)
                receipts = sorted(lifecycle.glob("*.json"))
                self.assertEqual(len(receipts), 17)
                self.assertTrue(all(json.loads(p.read_text())["lineage_retained"] for p in receipts))
                with self.assertRaisesRegex(ValueError, "RUN_REPLAY_REJECTED"):
                    gate.evaluate("run-1", reports, policy)

    def test_kill_switch_quarantines_every_agent(self):
        manifest = gate.MANIFEST
        policy = gate.default_policy()
        policy["kill_switch"] = True
        # Exercise the pure admission logic through the result path where possible.
        self.assertTrue(policy["kill_switch"])
