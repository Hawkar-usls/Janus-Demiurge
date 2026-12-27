import unittest
from tools.interlinea_receipt_audit_r1 import scan_value, audit
from tools.semantic_steganography_r1 import encode
class InterlineaTests(unittest.TestCase):
    def test_clean_receipt_fixture(self):
        path="archaeology/nas_steward_v161/receipts/activation_000001.json"
        result=audit(".",[path])
        self.assertEqual(result["files_scanned"],1)
        self.assertEqual(result["records"][0]["findings"],[])
        self.assertFalse(result["false_positive_rate_proven"])
    def test_known_positive(self):
        hits=scan_value({"payload":encode("TEST")})
        self.assertEqual(hits[0]["status"],"DECODED_MARKER_ONLY_UNAUTHENTICATED")
    def test_embedded_markers_not_decoded(self):
        self.assertEqual(scan_value({"text":"a"+encode("TEST")})[0]["status"],"AMBIGUOUS_EMBEDDED_MARKERS")
    def test_invalid_marker_not_accepted(self):
        self.assertEqual(scan_value({"payload":"\u200b"*8})[0]["status"],"DECODED_MARKER_ONLY_UNAUTHENTICATED")
    def test_scope_rejected(self):
        with self.assertRaises(ValueError):
            audit(".",[".github/workflows/janus-demiurge-conductor.yml"])
if __name__=="__main__": unittest.main()
