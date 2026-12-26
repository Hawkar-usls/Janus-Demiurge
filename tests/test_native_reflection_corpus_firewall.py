"""Fail-closed regression tests for native corpus reflection control artifacts."""
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from janus_model.corpus import build_corpus, is_reflection_control_path, iter_source_files
from tools.registry_adaptive_curriculum import select_sources


class ReflectionCorpusFirewallTests(unittest.TestCase):
    def test_reflection_control_paths_are_denied_at_any_depth(self):
        for path in (
            "reflection-raw/run.json",
            "reflection-quality/quality.json",
            "reflection-evidence/evidence.json",
            "GOD_DIALOGUES/reflection-raw/run.json",
            "research/reflection-quality/quality.json",
            "GOD_DIALOGUES/history.json",
            "native-reflection/run.json",
            "nested/REFLECTION_RAW/run.json",
        ):
            with self.subTest(path=path):
                self.assertTrue(is_reflection_control_path(path))
        self.assertFalse(is_reflection_control_path("research/independent_source.json"))

    def test_manifest_cannot_override_reflection_denial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "EYE/training/EYE-META-REGISTRY-TRAINING-MANIFEST-v1.0.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"corpus_contract": {
                "excluded_generated_prefixes": [],
                "excluded_generated_exact_paths": [],
            }}), encoding="utf-8")
            for rel in (
                "reflection-raw/run.json",
                "nested/reflection-quality/receipt.json",
                "nested/reflection-evidence/review.json",
                "GOD_DIALOGUES/history.json",
                "native-reflection/run.json",
                "research/allowed.json",
            ):
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{"data":"sentinel"}', encoding="utf-8")
            selected = {p.relative_to(root).as_posix() for p in iter_source_files(root)}
            self.assertIn("research/allowed.json", selected)
            self.assertFalse(any(is_reflection_control_path(path) for path in selected))

    def test_adaptive_selector_refuses_direct_reflection_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for rel, marker in (("reflection-raw/run.json", "BLOCKED_DIRECT_ROW"),
                                ("research/source.json", "ALLOWED_DIRECT_ROW")):
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                raw = json.dumps({"body": marker + "x" * 1000}).encode()
                path.write_bytes(raw)
                rows.append({"path": rel, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)})
            output, records, _ = select_sources(
                root, rows, root, lambda text: text, {}, {},
                resources={"memory_available_bytes": 8 * 1024**3,
                           "disk_available_bytes": 8 * 1024**3, "memory_measured": True})
            self.assertIn("ALLOWED_DIRECT_ROW", output)
            self.assertNotIn("BLOCKED_DIRECT_ROW", output)
            self.assertEqual([r["path"] for r in records], ["research/source.json"])

    def test_actual_build_corpus_outputs_exclude_reflection_bytes(self):
        # Temporary regression fixtures only; no model training or research
        # evidence. Exercise the actual builder and both split modes.
        def split_payload(marker, holdout, count):
            for nonce in range(1000):
                raw = json.dumps({"body": marker + "x" * count, "nonce": nonce}).encode()
                if (int(hashlib.sha256(raw).hexdigest()[:8], 16) % 10 == 0) == holdout:
                    return raw
            self.fail("failed to construct deterministic split fixture")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "registry"
            root.mkdir()
            def write(rel, raw):
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
            write("EYE/training/EYE-META-REGISTRY-TRAINING-MANIFEST-v1.0.json",
                  b'{"corpus_contract":{"excluded_generated_prefixes":[],"excluded_generated_exact_paths":[]}}')
            write("research/train.json", split_payload("ALLOWED_TRAIN_MARKER", False, 65000))
            write("research/holdout.json", split_payload("ALLOWED_HOLDOUT_MARKER", True, 15000))
            blocked = {
                "reflection-raw/run.json": split_payload("BLOCKED_RAW_MARKER", False, 200),
                "nested/reflection-quality/receipt.json": split_payload("BLOCKED_QUALITY_MARKER", False, 200),
                "nested/reflection-evidence/receipt.json": split_payload("BLOCKED_EVIDENCE_MARKER", True, 200),
                "GOD_DIALOGUES/history.json": split_payload("BLOCKED_DIALOGUE_MARKER", False, 200),
                "native-reflection/run.json": split_payload("BLOCKED_NATIVE_MARKER", False, 200),
            }
            for rel, raw in blocked.items():
                write(rel, raw)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(["git", "-C", str(root), "-c", "user.name=Fixture",
                            "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture"], check=True)

            # Supply an offline, valid-shaped KEYMASTER fixture solely to
            # isolate the real registry collector from network/optional inputs.
            pack = b"KEYMASTER_UNIT_TEST_FIXTURE\n" * 3000
            sha = hashlib.sha256(pack).hexdigest()
            contributors = [
                {"id": str(i), "repository": f"fixture/repo{i}", "ref": "main",
                 "head_sha": "a" * 40, "provenance": "UNIT_TEST_ONLY",
                 "cohort": "CORE_5" if i < 5 else "EXTENDED_3",
                 "contributed_bytes": len(pack), "contribution_sha256": sha,
                 "training_pack_sha256": sha}
                for i in range(8)
            ]
            keymaster = {
                "schema": "janus.keymaster.learning_contribution_manifest.v2",
                "status": "READY_8_OF_8", "contributor_count": 8,
                "required_contributor_count": 8, "contributors": contributors,
                "training_only": True, "adaptive_holdout_inclusion": False,
                "frozen_anchor_inclusion": False, "training_material_is_truth": False,
                "contribution_grants_authority": False, "source_execution": False,
                "cross_repository_write": False, "authority_delta": 0,
                "training_pack_sha256": sha, "training_bytes": len(pack),
                "contribution_sha256": sha,
            }
            keymaster_pack = base / "keymaster.txt"
            keymaster_pack.write_bytes(pack)
            keymaster_manifest = base / "keymaster.json"
            keymaster_manifest.write_text(json.dumps(keymaster), encoding="utf-8")
            resources = {"memory_available_bytes": 8 * 1024**3,
                         "disk_available_bytes": 8 * 1024**3, "memory_measured": True}
            with patch("janus_model.corpus.DEFAULT_FRONTIER_MEMORY_TRAINING", base / "absent.txt"), \
                 patch("janus_model.corpus.DEFAULT_FRONTIER_MEMORY_MANIFEST", base / "absent.json"), \
                 patch("tools.registry_adaptive_curriculum.resource_headroom", return_value=resources):
                for mode, cap in (("capped", 300000), ("adaptive", None)):
                    with self.subTest(mode=mode):
                        out = base / mode
                        manifest = build_corpus(root, out, max_train_bytes=cap,
                                                keymaster_training_path=keymaster_pack,
                                                keymaster_manifest_path=keymaster_manifest)
                        train = (out / "train.txt").read_bytes()
                        holdout = (out / "holdout.txt").read_bytes()
                        self.assertIn(b"ALLOWED_TRAIN_MARKER", train)
                        self.assertIn(b"ALLOWED_HOLDOUT_MARKER", holdout)
                        for marker in (b"BLOCKED_RAW_MARKER", b"BLOCKED_QUALITY_MARKER",
                                       b"BLOCKED_EVIDENCE_MARKER", b"BLOCKED_DIALOGUE_MARKER",
                                       b"BLOCKED_NATIVE_MARKER"):
                            self.assertNotIn(marker, train)
                            self.assertNotIn(marker, holdout)
                        for row in manifest["records"]:
                            self.assertNotIn(row["path"], blocked)
                            self.assertFalse(is_reflection_control_path(row["path"]))


if __name__ == "__main__":
    unittest.main()
