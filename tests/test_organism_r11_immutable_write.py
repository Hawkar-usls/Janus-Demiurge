import base64
import hashlib
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from tools import key_cat_log_daily as key
from tools import algorithmic_r22_vault as vault

def http(code):
    return HTTPError("https://api.github.com/", code, "test", None, None)

class RecoveryContracts(unittest.TestCase):
    @patch.object(key.time, "sleep")
    def test_receipt_retries_identical_create(self, sleep):
        calls = []
        def call(url, method, token, body):
            calls.append((method, body.copy()))
            if len(calls) == 1:
                raise key.Hold("HTTP_409")
            return {"commit": {"sha": "a" * 40}}
        self.assertEqual(key.write_once("metabolism", "test", {"x": 1}, "mock", call), "a" * 40)
        self.assertEqual(calls[0], calls[1])
        self.assertNotIn("sha", calls[0][1])
        sleep.assert_called_once()

    @patch.object(key.time, "sleep")
    def test_reservation_stays_one_shot(self, sleep):
        with patch.object(key, "safe_call") as call:
            call.side_effect = key.Hold("HTTP_409")
            with self.assertRaises(key.Hold):
                key.write_once("reservations", "test", {}, "mock", call)
            call.assert_called_once()
            sleep.assert_not_called()

    @patch.object(key.time, "sleep")
    def test_receipt_bounded_conflict(self, sleep):
        with patch.object(key, "safe_call") as call:
            call.side_effect = key.Hold("HTTP_409")
            with self.assertRaises(key.Hold):
                key.write_once("metabolism", "test", {}, "mock", call)
            self.assertEqual(call.call_count, 4)

    @patch.object(key.time, "sleep")
    def test_nonconflict_not_retried(self, sleep):
        with patch.object(key, "safe_call") as call:
            call.side_effect = key.Hold("HTTP_422")
            with self.assertRaises(key.Hold):
                key.write_once("metabolism", "test", {}, "mock", call)
            call.assert_called_once()

    @patch.object(vault.time, "sleep")
    def test_vault_adopts_only_identical_concurrent_bytes(self, sleep):
        raw = b"immutable research weights"
        expected = hashlib.sha256(raw).hexdigest()
        obj = json.dumps({"content": base64.b64encode(raw).decode(), "sha": "b"*40}).encode()
        with patch.object(vault, "request", side_effect=[http(404), http(409), obj]) as req:
            self.assertTrue(vault.save(raw, expected, "mock")["roundtrip"])
            self.assertEqual(req.call_count, 3)
            self.assertNotIn("sha", req.call_args_list[1].args[3])
    
    @patch.object(vault.time, "sleep")
    def test_vault_rejects_wrong_concurrent_bytes(self, sleep):
        raw = b"expected"
        expected = hashlib.sha256(raw).hexdigest()
        wrong = json.dumps({"content": base64.b64encode(b"wrong").decode(), "sha": "b"*40}).encode()
        with patch.object(vault, "request", side_effect=[http(404), http(409), wrong]):
            with self.assertRaises(ValueError):
                vault.save(raw, expected, "mock")

    @patch.object(vault.time, "sleep")
    def test_vault_conflict_is_bounded(self, sleep):
        raw = b"expected"
        with patch.object(vault, "request", side_effect=[http(404), http(409)]*4) as req:
            with self.assertRaises(HTTPError):
                vault.save(raw, hashlib.sha256(raw).hexdigest(), "mock")
            self.assertEqual(req.call_count, 8)

if __name__ == "__main__":
    unittest.main()
