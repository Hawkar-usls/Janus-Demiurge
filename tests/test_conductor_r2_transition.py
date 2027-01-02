import unittest
from tools.conductor_r2_transition import begin, advance, seal

HEAD = "a" * 40
PARENT = "b" * 64
EXAM = {"independent": True, "survive": "PASS", "maat": "PASS", "head_sha": HEAD, "sha256": "c" * 64}


class TransitionTests(unittest.TestCase):
    def test_pass_path(self):
        r = begin("event-1", "organ-1", HEAD, PARENT)
        self.assertEqual(r["claim"], begin("event-1", "organ-1", HEAD, PARENT)["claim"])
        for state in ("EXECUTE", "INDEPENDENT_EXAM", "PASS", "REGISTRY", "HIBERNATE"):
            r = advance(r, state, exam=EXAM)
        self.assertEqual(r["state"], "HIBERNATE")
        self.assertFalse(r["authority"])
        self.assertEqual(r["exam_receipt_sha256"], EXAM["sha256"])

    def test_recovery_and_budget(self):
        r = begin("event-2", "organ-1", HEAD, PARENT)
        r = advance(advance(r, "EXECUTE"), "HOLD")
        for i in range(2):
            r = advance(r, "REPAIR", repair_evidence=seal({"attempt": i}))
            r = advance(r, "RE_EXAM")
            r = advance(r, "HOLD")
        with self.assertRaisesRegex(ValueError, "REPAIR_NOT_ADMITTED"):
            advance(r, "REPAIR", repair_evidence="d" * 64)
        self.assertEqual(advance(advance(r, "REGISTRY"), "HIBERNATE")["state"], "HIBERNATE")

    def test_no_fake_pass(self):
        r = advance(advance(begin("event-3", "organ", HEAD, PARENT), "EXECUTE"), "INDEPENDENT_EXAM")
        for bad in (None, {}, {**EXAM, "independent": False}, {**EXAM, "maat": "HOLD"}, {**EXAM, "head_sha": "d" * 40}):
            with self.assertRaisesRegex(ValueError, "EXAM_NOT_ATTESTED"):
                advance(r, "PASS", exam=bad)
        with self.assertRaisesRegex(ValueError, "ILLEGAL_TRANSITION"):
            advance(r, "HIBERNATE")

    def test_identity_and_no_duplicate_authority(self):
        self.assertNotEqual(begin("event-1", "organ", HEAD, PARENT)["claim"], begin("event-2", "organ", HEAD, PARENT)["claim"])
        with self.assertRaisesRegex(ValueError, "PROVENANCE"):
            begin("event", "organ", "bad", PARENT)


if __name__ == "__main__":
    unittest.main()
