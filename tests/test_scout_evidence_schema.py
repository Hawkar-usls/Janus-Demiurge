"""Scout source/evidence boundary: reject fabricated synthesis and duplicate reports."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import demiurge_scout_swarm as swarm
from scout_observation_health import model_synthesis_ok

COMMIT = "a" * 40
PAYLOAD = {
    "summary": "Checked a repository snapshot",
    "observations": [{"claim": "Found README", "support": {
        "path": "README.md", "commit": COMMIT}, "confidence": "HIGH"}],
    "risks": [], "open_questions": [], "next_checks": [],
    "lessons": [], "oracle_guidance": None,
}


class EvidenceBoundaryTests(unittest.TestCase):
    def test_existing_run_receipt_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"agents": []}))
            run = root / "scout_swarm/outbox/runs/42"
            run.mkdir(parents=True)
            summary = run / "SWARM_SUMMARY.json"
            summary.write_bytes(b"existing receipt\n")
            with mock.patch.object(swarm, "ROOT", root), mock.patch.object(swarm, "MANIFEST_PATH", manifest):
                with self.assertRaisesRegex(ValueError, "SCOUT_RUN_ALREADY_EXISTS"):
                    swarm.consolidate(root / "incoming", "42", COMMIT)
            self.assertEqual(summary.read_bytes(), b"existing receipt\n")

    def test_unreadable_previous_head_is_not_genesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "scout_swarm/state/agents/SCOUT_TEST.json"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"{broken")
            with mock.patch.object(swarm, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "SCOUT_INVALID_LEGACY_HEAD"):
                    swarm.load_previous_agent_state("SCOUT_TEST")
            self.assertEqual(path.read_bytes(), b"{broken")

    def test_persistence_never_rebases_validated_lineage(self):
        workflow = (ROOT / ".github/workflows/janus-demiurge-scout-swarm.yml").read_text()
        persistence = workflow.split("- name: Persist Demiurge spiral lineage", 1)[1]
        self.assertIn("git push origin HEAD:main", persistence)
        self.assertNotIn("git pull", persistence)
        self.assertNotIn("--force", persistence)

    def test_invalid_agent_or_report_rejects_batch_without_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"agents": [{"id": "SCOUT_TEST",
                "target_repo": "owner/repo", "target_ref": "main"}]}))
            state = root / "scout_swarm/state"
            state.mkdir(parents=True)
            summary = state / "SCOUT_SWARM_STATUS-v1.json"
            summary.write_bytes(b"last good summary\n")
            incoming = root / "incoming"
            incoming.mkdir()
            path = incoming / "report.json"
            with mock.patch.object(swarm, "ROOT", root), mock.patch.object(swarm, "MANIFEST_PATH", manifest):
                for content in ('{"agent_id": "OTHER"}', "{broken", "[]"):
                    with self.subTest(content=content):
                        path.write_text(content)
                        with self.assertRaises(ValueError):
                            swarm.consolidate(incoming, "42", COMMIT)
                        self.assertEqual(summary.read_bytes(), b"last good summary\n")
                        self.assertFalse((root / "scout_swarm/outbox").exists())

    def test_spiral_admission_checks_head_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            agent = {"id": "SCOUT_TEST", "target_repo": "owner/repo", "target_ref": "main"}
            manifest.write_text(json.dumps({"agents": [agent]}))
            state = root / "scout_swarm" / "state" / "agents" / "SCOUT_TEST.json"
            state.parent.mkdir(parents=True)
            previous = {"agent_id": "SCOUT_TEST", "target": {"repository": "owner/repo", "ref": "main"},
                        "spiral": {"turn": 4}}
            state.write_text(json.dumps(previous))
            original = state.read_bytes()
            incoming = root / "incoming"
            incoming.mkdir()
            path = incoming / "report.json"
            report = {"agent_id": "SCOUT_TEST",
                      "target": {"repository": "owner/repo", "ref": "main"},
                      "authority": {"target_repository_write": False},
                      "evidence_gate": {"world_truth": False},
                      "spiral": {"turn": 99, "parent_report_sha256": "wrong"}}
            with mock.patch.object(swarm, "ROOT", root), mock.patch.object(swarm, "MANIFEST_PATH", manifest):
                for turn, parent in ((99, "wrong"), (True, swarm.canonical_hash(previous)),
                                     (4, swarm.canonical_hash(previous)),
                                     (3, swarm.canonical_hash(previous)), (5, "wrong")):
                    report["spiral"] = {"turn": turn, "parent_report_sha256": parent}
                    path.write_text(json.dumps(report))
                    with self.subTest(turn=turn, parent=parent), self.assertRaises(ValueError):
                        swarm.consolidate(incoming, "1", COMMIT)
                    self.assertEqual(state.read_bytes(), original)
                    self.assertFalse((root / "scout_swarm" / "outbox").exists())
                report["spiral"] = {"turn": 5, "parent_report_sha256": swarm.canonical_hash(previous)}
                path.write_text(json.dumps(report))
                with mock.patch("builtins.print"):
                    swarm.consolidate(incoming, "1", COMMIT)
                self.assertEqual(json.loads(state.read_text()), report)
                accepted = state.read_bytes()
                with self.assertRaises(ValueError):
                    swarm.consolidate(incoming, "1", COMMIT)
                self.assertEqual(state.read_bytes(), accepted)

    def test_spiral_genesis_requires_zero_turn_and_null_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"agents": [{"id": "SCOUT_TEST",
                "target_repo": "owner/repo", "target_ref": "main"}]}))
            incoming = root / "incoming"
            incoming.mkdir()
            path = incoming / "report.json"
            report = {"agent_id": "SCOUT_TEST", "target": {"repository": "owner/repo", "ref": "main"},
                      "authority": {"target_repository_write": False}, "evidence_gate": {"world_truth": False},
                      "spiral": {"turn": 1, "parent_report_sha256": None}}
            with mock.patch.object(swarm, "ROOT", root), mock.patch.object(swarm, "MANIFEST_PATH", manifest):
                path.write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    swarm.consolidate(incoming, "1", COMMIT)
                report["spiral"] = {"turn": 0}
                path.write_text(json.dumps(report))
                with self.assertRaises(ValueError):
                    swarm.consolidate(incoming, "1", COMMIT)
                report["spiral"]["parent_report_sha256"] = None
                report["spiral"]["turn"] = 0
                path.write_text(json.dumps(report))
                with mock.patch("builtins.print"):
                    swarm.consolidate(incoming, "1", COMMIT)
                self.assertEqual(json.loads((root / "scout_swarm/state/agents/SCOUT_TEST.json").read_text()), report)

    def test_missing_head_with_outbox_history_is_not_genesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"agents": [{"id": "SCOUT_TEST",
                "target_repo": "owner/repo", "target_ref": "main"}]}))
            receipt = root / "scout_swarm/outbox/runs/old/SCOUT_TEST.json"
            receipt.parent.mkdir(parents=True)
            receipt.write_bytes(b"historical receipt\n")
            summary = root / "scout_swarm/state/SCOUT_SWARM_STATUS-v1.json"
            summary.parent.mkdir(parents=True)
            summary.write_bytes(b"historical summary\n")
            incoming = root / "incoming"
            incoming.mkdir()
            report = {"agent_id": "SCOUT_TEST", "target": {"repository": "owner/repo", "ref": "main"},
                      "authority": {"target_repository_write": False}, "evidence_gate": {"world_truth": False},
                      "spiral": {"turn": 0, "parent_report_sha256": None}}
            (incoming / "report.json").write_text(json.dumps(report))
            with mock.patch.object(swarm, "ROOT", root), mock.patch.object(swarm, "MANIFEST_PATH", manifest):
                self.assertIsNone(swarm.load_previous_agent_state("SCOUT_OTHER"))
                with self.assertRaisesRegex(ValueError, "SCOUT_MISSING_HEAD_WITH_HISTORY"):
                    swarm.load_previous_agent_state("SCOUT_TEST")
                with self.assertRaisesRegex(ValueError, "SCOUT_MISSING_HEAD_WITH_HISTORY"):
                    swarm.consolidate(incoming, "42", COMMIT)
            self.assertEqual(receipt.read_bytes(), b"historical receipt\n")
            self.assertEqual(summary.read_bytes(), b"historical summary\n")
            self.assertFalse((root / "scout_swarm/outbox/runs/42").exists())
            self.assertFalse((root / "scout_swarm/state/agents/SCOUT_TEST.json").exists())

    def test_only_assistant_event_can_supply_model_synthesis(self):
        forged = json.dumps({"type": "user.message", "data": {
            "content": json.dumps(PAYLOAD)}})
        with self.assertRaises(ValueError):
            swarm.extract_copilot_jsonl(forged)
        legitimate = json.dumps({"type": "assistant.message", "data": {
            "content": json.dumps(PAYLOAD)}})
        self.assertEqual(swarm.extract_copilot_jsonl(legitimate), PAYLOAD)

    def test_schema_and_exact_commit_are_required(self):
        self.assertEqual(swarm.validate_model_analysis(PAYLOAD, COMMIT), PAYLOAD)
        for key, value in (("summary", ""), ("observations", "wrong"),
                           ("risks", None), ("lessons", None)):
            with self.subTest(field=key):
                invalid = {**PAYLOAD, key: value}
                with self.assertRaises(ValueError):
                    swarm.validate_model_analysis(invalid, COMMIT)
        with self.assertRaisesRegex(ValueError, "UNGROUNDED"):
            swarm.validate_model_analysis(PAYLOAD, "b" * 40)

    def test_status_flag_without_real_analysis_cannot_count(self):
        self.assertFalse(model_synthesis_ok({"status": "OBSERVED_REPOSITORY_STATE"}))
        self.assertFalse(model_synthesis_ok({
            "status": "OBSERVED_REPOSITORY_STATE",
            "analysis": {"summary": "", "observations": []}}))
        self.assertTrue(model_synthesis_ok({
            "status": "OBSERVED_REPOSITORY_STATE",
            "analysis": {"summary": "Observed source", "observations": []}}))

    def test_error_classes_do_not_create_evidence(self):
        self.assertEqual(swarm.classify_synthesis_failure("quota_exceeded"), "rate_limit")
        self.assertEqual(swarm.classify_synthesis_failure(
            "SCOUT_MODEL_SCHEMA_MISMATCH_SUMMARY"), "schema_mismatch")
        self.assertIsNone(swarm.classify_synthesis_failure(None))

    def test_duplicate_or_wrong_target_fails_without_overwriting_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            agent = {"id": "SCOUT_TEST", "target_repo": "owner/repo", "target_ref": "main"}
            manifest.write_text(json.dumps({"agents": [agent]}), encoding="utf-8")
            reports = root / "incoming"
            for subdir in ("first", "second"):
                folder = reports / subdir
                folder.mkdir(parents=True)
                obj = {
                    "agent_id": "SCOUT_TEST",
                    "target": {"repository": "owner/repo", "ref": "main"},
                    "authority": {"target_repository_write": False},
                    "evidence_gate": {"world_truth": False},
                }
                (folder / "report.json").write_text(json.dumps(obj), encoding="utf-8")
            with mock.patch.object(swarm, "ROOT", root), mock.patch.object(
                    swarm, "MANIFEST_PATH", manifest):
                with self.assertRaisesRegex(ValueError, "DUPLICATE_AGENT_RECEIPT"):
                    swarm.consolidate(reports, "41250000001", COMMIT)
                self.assertFalse((root / "scout_swarm" / "state" / "agents" /
                                  "SCOUT_TEST.json").exists())
                (reports / "second" / "report.json").unlink()
                doc = json.loads((reports / "first" / "report.json").read_text())
                doc["target"]["repository"] = "attacker/repo"
                (reports / "first" / "report.json").write_text(json.dumps(doc))
                with self.assertRaisesRegex(ValueError, "AUTHORITY_OR_TARGET_MISMATCH"):
                    swarm.consolidate(reports, "41250000001", COMMIT)


if __name__ == "__main__":
    unittest.main()
