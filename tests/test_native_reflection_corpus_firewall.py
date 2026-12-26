"""Fail-closed regression tests for native corpus reflection control artifacts."""
import json
import tempfile
import unittest
from pathlib import Path

from janus_model.corpus import is_reflection_control_path, iter_source_files


class ReflectionCorpusFirewallTests(unittest.TestCase):
    def test_reflection_control_paths_are_denied_at_any_depth(self):
        for path in (
            "reflection-raw/run.json",
            "reflection-quality/quality.json",
            "reflection-evidence/evidence.json",
            "GOD_DIALOGUES/reflection-raw/run.json",
            "research/reflection-quality/quality.json",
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
                "reflection-raw/secret.json",
                "nested/reflection-quality/receipt.json",
                "nested/reflection-evidence/review.json",
                "research/allowed.json",
            ):
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{"data":"sentinel"}', encoding="utf-8")
            selected = {p.relative_to(root).as_posix() for p in iter_source_files(root)}
            self.assertIn("research/allowed.json", selected)
            self.assertFalse(any("reflection-" in path for path in selected))


if __name__ == "__main__":
    unittest.main()
