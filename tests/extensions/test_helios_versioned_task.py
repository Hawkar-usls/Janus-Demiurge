import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from tools.extensions import helios_learning_cycle as cycle

class VersionedTaskTests(unittest.TestCase):
    def test_active_hash_and_untrusted_candidates(self):
        active = "b" * 64
        body = {"schema":"janus.helios.public_candidates.v1","task_sha256":active,"candidates":[
            {"candidate_id":"ok","task_sha256":active,"consent_version":"HELIOS_NATIVE_CALIBRATION_2026_10_31"},
            {"candidate_id":"old","task_sha256":"a"*64,"consent_version":"HELIOS_NATIVE_CALIBRATION_2026_10_31"},
            {"candidate_id":"../unsafe","task_sha256":active,"consent_version":"HELIOS_NATIVE_CALIBRATION_2026_10_31"}]}
        with tempfile.TemporaryDirectory() as tmp, patch.object(cycle,"read_public",return_value=json.dumps(body).encode()):
            self.assertEqual([row["candidate_id"] for row in cycle.collect(Path(tmp))],["ok"])
        body["task_sha256"]="../unsafe"
        with tempfile.TemporaryDirectory() as tmp, patch.object(cycle,"read_public",return_value=json.dumps(body).encode()):
            with self.assertRaises(ValueError): cycle.collect(Path(tmp))

    def test_mixed_and_forged_task_are_rejected(self):
        row={"candidate_id":"one","task_sha256":"b"*64}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"MIXED_TASKS_REJECTED"):
                cycle.run_cycle(Path(tmp),[row,{**row,"task_sha256":"a"*64}])
            with patch.object(cycle,"read_public",return_value=b"forged"):
                with self.assertRaisesRegex(ValueError,"PINNED_TASK_HASH_REJECTED"):
                    cycle.run_cycle(Path(tmp),[row])

if __name__ == "__main__": unittest.main()


