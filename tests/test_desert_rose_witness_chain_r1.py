import hashlib
import json
import unittest
from tools.desert_rose_witness_chain_r1 import extend,canonical
class ChainTests(unittest.TestCase):
    def pair(self,status,start,end):
        raw=json.dumps({"id":123,"repository":{"full_name":"Hawkar-usls/Janus-Demiurge"},"status":status}).encode()
        receipt={"schema":"janus.desert_rose.github_poll_witness.r1","run_id":123,
            "raw_response_sha256":hashlib.sha256(raw).hexdigest(),"raw_response_bytes":len(raw),
            "status":status,"request_started_utc":start,"response_received_utc":end,
            "training_admission":False,"causal_inference":"NONE"}
        return receipt,raw
    def test_transition_window(self):
        a,raw=self.pair("pending","2026-12-24T12:00:00Z","2026-12-24T12:00:01Z")
        first=extend(None,a,raw)
        b,raw2=self.pair("in_progress","2026-12-24T12:00:10Z","2026-12-24T12:00:11Z")
        second=extend(first,b,raw2)
        self.assertEqual(second["sequence"],2)
        self.assertEqual(second["parent_chain_sha256"],first["chain_sha256"])
        self.assertEqual(second["transition_window_utc"]["after"],"2026-12-24T12:00:01Z")
    def test_tampered_raw_rejected(self):
        a,raw=self.pair("pending","a","b")
        with self.assertRaisesRegex(ValueError,"RAW_RECEIPT_MISMATCH"):extend(None,a,raw+b"x")
    def test_forged_parent_rejected(self):
        a,raw=self.pair("pending","a","b")
        parent=extend(None,a,raw);parent["status"]="completed"
        b,raw2=self.pair("in_progress","c","d")
        with self.assertRaisesRegex(ValueError,"PREVIOUS_CHAIN_INVALID"):extend(parent,b,raw2)
    def test_same_clock_rejected(self):
        a,raw=self.pair("pending","a","b")
        parent=extend(None,a,raw)
        b,raw2=self.pair("in_progress","b","c")
        with self.assertRaisesRegex(ValueError,"NON_MONOTONIC_POLLS"):extend(parent,b,raw2)
if __name__=="__main__":unittest.main()
