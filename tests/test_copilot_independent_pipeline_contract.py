"""Cheap, read-only contract: optional Copilot cannot gate native evidence paths.

This is a configuration/source contract, NOT a claim that training occurred.
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
WF = ROOT / ".github" / "workflows"


def read(path):
    return path.read_text(encoding="utf-8")


class CopilotIndependentPipelineContract(unittest.TestCase):
    def test_native_training_is_real_not_snapshot(self):
        native = read(WF / "janus-native-model.yml")
        self.assertIn("python -m janus_model.train_registry", native)
        self.assertIn("janus_terminal_training_relay.py", native)
        self.assertIn("forbidden = ('copilot', 'openai', 'anthropic', 'gemini', 'ollama')", native)
        self.assertNotIn("needs: model_preflight", native)
        trainer = read(ROOT / "janus_model" / "train_registry.py")
        self.assertIn("save_checkpoint(", trainer)
        self.assertNotRegex(trainer, r"(?i)copilot|snapshot_only")

    def test_conductor_and_r8_do_not_depend_on_scout(self):
        conductor = read(WF / "janus-demiurge-conductor.yml")
        r8 = read(WF / "janus-survive-r8-admission.yml")
        self.assertIn("python -m tools.demiurge_conductor", conductor)
        self.assertIn("python -m tools.conductor_survive_r8_admit", r8)
        self.assertIn('workflows: ["JANUS Demiurge Conductor v1"]', r8)
        for source in (conductor, r8):
            self.assertNotIn("needs: model_preflight", source)
            self.assertNotIn("scout-preflight-shadow-", source)
        self.assertNotRegex(read(ROOT / "tools" / "demiurge_conductor.py"), r"(?i)copilot|snapshot_only")
        self.assertNotRegex(read(ROOT / "tools" / "conductor_survive_r8_admit.py"), r"(?i)copilot|snapshot_only")

    def test_survive_and_maat_remain_separate_gates(self):
        survive = read(WF / "janus-survive-r7-admission.yml")
        maat = read(WF / "janus-g67-maat-anchor.yml")
        self.assertIn("python -m tools.conductor_survive_r7_admit", survive)
        self.assertIn("python -m tools.maat_g67_anchor_r1 gate", maat)
        self.assertIn("python -m tools.maat_g67_anchor_r1 evaluate", maat)
        self.assertIn("MAAT HOLD", maat)
        self.assertIn("NO_LOCALLY_ELIGIBLE_CANDIDATE", read(ROOT / "tools" / "maat_g67_anchor_r1.py"))
        self.assertNotIn("needs: model_preflight", maat)

    def test_copilot_quota_is_expected_fallback_not_training(self):
        scout = read(WF / "janus-demiurge-scout-swarm.yml")
        self.assertIn("RESTING_QUOTA", scout)
        self.assertIn("snapshot_only", scout)
        self.assertIn("QUOTA_EXHAUSTED", scout)
        self.assertNotIn("G67_PROMOTED_ON_SNAPSHOT", scout)


if __name__ == "__main__":
    unittest.main()
