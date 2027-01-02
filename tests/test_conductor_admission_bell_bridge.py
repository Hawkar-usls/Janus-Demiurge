import hashlib
import json
import os
import unittest
from unittest.mock import patch
from tools.conductor_admission_bell_bridge import bridge

ENTRY = {"repo": "Hawkar-usls/Janus-Demiurge", "workflow": "safe.yml",
         "organ_evidence_sha256": "a" * 64, "decision": "PASS", "exam": "PASS"}
ADMISSION = {"schema": "janus.conductor.organ_admission.v1", "entries": [ENTRY]}
DIGEST = hashlib.sha256(json.dumps(ADMISSION, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class BridgeTest(unittest.TestCase):
    def test_missing_attestation_holds(self):
        with patch.dict(os.environ, {"JANUS_ADMISSION_SHA256": ""}):
            self.assertEqual(bridge(ADMISSION)["status"], "HOLD_UNATTESTED_ADMISSION")

    def test_self_declared_pass_cannot_authorize(self):
        with patch.dict(os.environ, {"JANUS_ADMISSION_SHA256": "0" * 64}):
            self.assertEqual(bridge(ADMISSION, authorized=True)["status"], "HOLD_UNATTESTED_ADMISSION")

    def test_stop_holds_before_queue(self):
        with patch.dict(os.environ, {"JANUS_ADMISSION_SHA256": DIGEST, "JANUS_STOP": "true"}):
            self.assertEqual(bridge(ADMISSION, authorized=True)["status"], "HOLD_JANUS_STOP")

    def test_no_dispatch_authority(self):
        with patch.dict(os.environ, {"JANUS_ADMISSION_SHA256": DIGEST, "JANUS_STOP": "false"}):
            def read(path):
                raise RuntimeError("unavailable")
            self.assertEqual(bridge(ADMISSION, authorized=False, read=read)["status"], "HOLD_BRIDGE_PREFLIGHT_UNKNOWN")

    def test_requires_single_pass(self):
        bad = dict(ADMISSION, entries=[dict(ENTRY, exam="HOLD")])
        self.assertEqual(bridge(bad)["status"], "HOLD_ADMISSION")


if __name__ == "__main__":
    unittest.main()
