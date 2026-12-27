import unittest
from tools.semantic_relay_r1 import relay
class RelayTests(unittest.TestCase):
    def test_three_stage_integrity(self):
        r = relay("TACHYON: HOLD")
        self.assertTrue(r["all_hops_pass"])
        self.assertEqual([x["stage"] for x in r["receipts"]], ["TACHYON", "CORTEX", "DESERT_ROSE"])
        self.assertEqual(len({x["wire_sha256"] for x in r["receipts"]}), 1)
        self.assertFalse(r["champion_change"])
    def test_utf8(self):
        self.assertTrue(relay("Прогноз: HOLD ❤️")["all_hops_pass"])
if __name__ == "__main__":
    unittest.main()
