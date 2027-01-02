import base64
import hashlib
import unittest
from tools.conductor_cross_repo_queue import plan

RAW = b"name: Safe\\non:\\n  workflow_dispatch:\\n"
BLOB = hashlib.sha1(b"blob " + str(len(RAW)).encode() + b"\\0" + RAW).hexdigest()
SHA = "a" * 40
ADMISSION = [{"repo": "Hawkar-usls/Janus-Demiurge", "workflow": "safe.yml",
              "organ_evidence_sha256": "b" * 64}]


def reader(path):
    if path.endswith("/commits/main"):
        return {"sha": SHA}
    if "/contents/" in path:
        return {"encoding": "base64", "sha": BLOB, "content": base64.b64encode(RAW).decode()}
    if "/runs?" in path:
        return {"total_count": 0}
    if "/actions/workflows/" in path:
        return {"id": 10, "state": "active", "path": ".github/workflows/safe.yml"}
    raise AssertionError(path)


class QueueTest(unittest.TestCase):
    def test_no_dispatch_authority(self):
        p = plan(ADMISSION, read=reader, stop=False)
        self.assertFalse(p["authority"])
        self.assertEqual(p["dispatch_count"], 0)
        self.assertEqual(p["entries"][0]["reason"], "BELL_CLAIM_AND_CUSTODY_REQUIRED")

    def test_stop(self):
        self.assertEqual(plan(ADMISSION, read=reader, stop=True)["entries"][0]["reason"], "JANUS_STOP")

    def test_active(self):
        def active(path):
            return {"total_count": 1} if "status=in_progress" in path else reader(path)
        self.assertEqual(plan(ADMISSION, read=active, stop=False)["entries"][0]["decision"], "SKIP")

    def test_api_failure_closed(self):
        def broken(path):
            if "/runs?" in path:
                return {}
            return reader(path)
        self.assertEqual(plan(ADMISSION, read=broken, stop=False)["entries"][0]["reason"], "ACTIVE_UNKNOWN")

    def test_reject_duplicate(self):
        with self.assertRaisesRegex(ValueError, "DUPLICATE_ADMISSION"):
            plan(ADMISSION * 2, read=reader, stop=False)

    def test_reject_unknown_stop(self):
        with self.assertRaisesRegex(ValueError, "STOP_STATE_UNKNOWN"):
            plan(ADMISSION, read=reader)

    def test_reject_unattested_organ(self):
        with self.assertRaisesRegex(ValueError, "ORGAN_EVIDENCE"):
            plan([{"repo": ADMISSION[0]["repo"], "workflow": "safe.yml"}], read=reader, stop=False)


if __name__ == "__main__":
    unittest.main()
