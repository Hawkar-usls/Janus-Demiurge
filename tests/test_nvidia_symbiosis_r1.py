import io
import json
import unittest
from unittest.mock import patch
from tools.nvidia_symbiosis import AdmissionError, NvidiaPool

class TestNvidiaPool(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict("os.environ", {
            "JANUS_NVIDIA_ENABLED":"1", "JANUS_NVIDIA_FREE_ONLY_VERIFIED":"1",
            "NVIDIA_API_KEY":"synthetic-test-only"}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.calls = []
        self.pool = NvidiaPool(transport=self.transport)

    def transport(self, request, timeout):
        self.calls.append(request)
        return io.BytesIO(json.dumps({"model":"mock", "choices":[
            {"message":{"content":"OK"}}], "usage":{"total_tokens":3}}).encode())

    def test_disabled(self):
        with patch.dict("os.environ", {"JANUS_NVIDIA_ENABLED":"0"}):
            with self.assertRaises(AdmissionError):
                self.pool.catalog()
        self.assertEqual(self.calls, [])

    def test_free_gate(self):
        with patch.dict("os.environ", {"JANUS_NVIDIA_FREE_ONLY_VERIFIED":"0"}):
            with self.assertRaises(AdmissionError):
                self.pool.catalog()
        self.assertEqual(self.calls, [])

    def test_missing_key(self):
        with patch.dict("os.environ", {"NVIDIA_API_KEY":""}):
            with self.assertRaises(AdmissionError):
                self.pool.catalog()
        self.assertEqual(self.calls, [])

    def test_private_gate(self):
        with self.assertRaises(AdmissionError):
            self.pool.infer("openai/gpt-oss-20b", "test")
        self.assertEqual(self.calls, [])

    def test_model_gate(self):
        with self.assertRaises(AdmissionError):
            self.pool.infer("unknown", "test", public_synthetic=True)
        self.assertEqual(self.calls, [])

    def test_token_gate(self):
        with self.assertRaises(AdmissionError):
            self.pool.infer("openai/gpt-oss-20b", "test", public_synthetic=True, max_tokens=257)
        self.assertEqual(self.calls, [])

    def test_infer_and_budget(self):
        result = self.pool.infer("openai/gpt-oss-20b", "test", public_synthetic=True)
        self.assertEqual(result["text"], "OK")
        self.assertEqual(result["provenance"], "external_model_output_unverified")
        self.assertEqual(self.calls[0].full_url, "https://integrate.api.nvidia.com/v1/chat/completions")
        with self.assertRaises(AdmissionError):
            self.pool.catalog()
        self.assertEqual(len(self.calls), 1)

if __name__ == "__main__":
    unittest.main()
