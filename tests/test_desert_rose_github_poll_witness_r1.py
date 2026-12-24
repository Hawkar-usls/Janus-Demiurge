"""Offline tests for raw GitHub witness. No network, no credentials."""
import hashlib
import json
import unittest
from email.message import Message
from tools.desert_rose_github_poll_witness_r1 import capture

class FakeResponse:
    def __init__(self, body):
        self.body=body
        self.headers=Message()
        self.headers["Date"]="Thu, 24 Dec 2026 12:00:00 GMT"
    def __enter__(self): return self
    def __exit__(self,*args): return False
    def read(self,n): return self.body

class WitnessTests(unittest.TestCase):
    def test_raw_digest_and_fail_closed(self):
        raw=json.dumps({"id":123,"repository":{"full_name":"Hawkar-usls/Janus-Demiurge"},
                        "status":"pending","run_attempt":1}).encode()
        receipt,body=capture(123,"test-token",opener=lambda request,timeout:FakeResponse(raw))
        self.assertEqual(body,raw)
        self.assertEqual(receipt["raw_response_sha256"],hashlib.sha256(raw).hexdigest())
        self.assertEqual(receipt["status"],"pending")
        self.assertFalse(receipt["training_admission"])
        self.assertIsNone(receipt["clock_skew_ms"])
    def test_reject_wrong_run(self):
        raw=b'{"id":999,"repository":{"full_name":"Hawkar-usls/Janus-Demiurge"}}'
        with self.assertRaisesRegex(ValueError,"SOURCE_IDENTITY_MISMATCH"):
            capture(123,"test-token",opener=lambda request,timeout:FakeResponse(raw))
    def test_reject_wrong_repository(self):
        raw=b'{"id":123,"repository":{"full_name":"attacker/repo"}}'
        with self.assertRaisesRegex(ValueError,"SOURCE_IDENTITY_MISMATCH"):
            capture(123,"test-token",opener=lambda request,timeout:FakeResponse(raw))
    def test_reject_run_id(self):
        with self.assertRaisesRegex(ValueError,"INVALID_RUN_ID"):
            capture(-1,"test-token")
if __name__=="__main__":unittest.main()
