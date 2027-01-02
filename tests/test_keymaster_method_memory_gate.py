import unittest
from janus_model.keymaster_method_memory_gate import assess_method_memory
T = {"from_type": "THREE_SHEET_DISJUNCTIVE_CSP", "to_type": "EP_COMPACT_REPRESENTATION"}
class GateTests(unittest.TestCase):
    def test_historical_scope_mismatch(self):
        self.assertEqual(assess_method_memory(T, [{"from_type": "G3", "to_type": "LoRA"}])["status"], "ABSTAIN")
    def test_missing_exam(self):
        self.assertEqual(assess_method_memory(T, [dict(T, method="x", measured_gain=1)])["status"], "ABSTAIN")
    def test_no_target(self):
        self.assertEqual(assess_method_memory(None, [])["status"], "ABSTAIN")
    def test_positive_and_negative_controls(self):
        e = dict(T, method="x", evidence_ref="sha256:verified", measured_gain=.2, independent_exam="PASS", survive="PASS", maat="PASS", provenance_verified=True, production_admission=True)
        self.assertEqual(assess_method_memory(T, [e])["status"], "ELIGIBLE_SHADOW_ONLY")
        for change in ({"maat": "HOLD"}, {"measured_gain": -1}, {"provenance_verified": False}, {"production_admission": False}):
            self.assertEqual(assess_method_memory(T, [dict(e, **change)])["status"], "ABSTAIN")
if __name__ == "__main__":
    unittest.main()
