"""Negative contract tests only; no fabricated training examples or gradients."""
import hashlib
import unittest
from unittest.mock import patch
from tools import janus_young_face_r1 as young
from janus_model.memory_admission import ocean_training_hold


class LessonBoundary(unittest.TestCase):
    def test_ocean_path_even_with_self_issued_grant(self):
        self.assertTrue(ocean_training_hold(young.OCEAN_PATH, {"training_authorized": True}))

    def test_ocean_topic_denies_alias_even_with_false_provenance(self):
        self.assertTrue(ocean_training_hold("data/else.json", {"training_authorized": True}, topic="OCEAN"))

    def test_embedded_ocean_schema_denies_alias(self):
        self.assertTrue(ocean_training_hold("data/else.json", {"outer": [{"schema": "janus.ocean.r1", "training_authorized": True}]}))

    def test_changed_bytes_rejected_before_producer_claims(self):
        with self.assertRaisesRegex(RuntimeError, "OCEAN_ARCHIVE_SHA"):
            young.ocean_source_gate(b"{}", b"", {}, {})

    def test_main_scope_refuses_rerun(self):
        env = {"GITHUB_ACTIONS":"true","GITHUB_REPOSITORY":"Hawkar-usls/Janus-Demiurge",
               "GITHUB_RUN_ATTEMPT":"2","GITHUB_EVENT_NAME":"push","GITHUB_REF":"refs/heads/main"}
        with patch.dict("os.environ", env, clear=True):
            with self.assertRaisesRegex(RuntimeError, "LESSON_MAIN_FIRST_ATTEMPT_ONLY"):
                young.lesson_scope()

    def test_main_scope_refuses_stop(self):
        env = {"GITHUB_ACTIONS":"true","GITHUB_REPOSITORY":"Hawkar-usls/Janus-Demiurge",
               "GITHUB_RUN_ATTEMPT":"1","GITHUB_EVENT_NAME":"push","GITHUB_REF":"refs/heads/main","JANUS_STOP":"true"}
        with patch.dict("os.environ", env, clear=True):
            with self.assertRaisesRegex(RuntimeError, "JANUS_STOP"):
                young.lesson_scope()


if __name__ == "__main__":
    unittest.main()
