import unittest
from tools.interlinea_json_anomalies_r1 import scan_anomalies
class JsonAnomalyTests(unittest.TestCase):
    def test_normalized_key_collision(self):
        self.assertIn("NORMALIZED_KEY_COLLISION",[x["status"] for x in scan_anomalies({"Name":1,"name":2})])
    def test_invisible_key(self):
        self.assertIn("INVISIBLE_CODEPOINT_IN_KEY",[x["status"] for x in scan_anomalies({"a\u200bb":1})])
    def test_unlabeled_base64_not_detected(self):
        self.assertEqual(scan_anomalies({"ordinary":"QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo="}),[])
    def test_labeled_base64_only_candidate(self):
        self.assertIn("POSSIBLE_LABELED_BASE64",[x["status"] for x in scan_anomalies({"payload_base64":"QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo="})])
    def test_bidi_controls(self):
        self.assertIn("OTHER_INVISIBLE_CODEPOINTS",[x["status"] for x in scan_anomalies({"text":"abc\u202edef"})])
if __name__=="__main__": unittest.main()
