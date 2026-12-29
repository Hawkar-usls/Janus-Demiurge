"""Read-only R2.1 rule-custody checks on real immutable history."""
import copy
import json
import unittest
from pathlib import Path

from tools import conductor_epistemic_intake_r2 as lane


class EpistemicRuleCustodyTests(unittest.TestCase):
    def test_exact_current_and_legacy_rule_equivalence(self):
        lane.verify_rule_revision("HEAD")
        self.assertNotEqual(lane.LEGACY_RULE_BLOB, lane.RULE_BLOB)
        self.assertNotEqual(lane.LEGACY_CUTOFF, lane.CUTOFF)
        self.assertEqual(lane.DIR.name, "R2_1")

    def test_unapproved_publication_rule_rejected(self):
        with self.assertRaisesRegex(ValueError, "PUBLICATION_RULE"):
            lane.rule_pin(lane.LEGACY_CUTOFF, lane.RULE_BLOB, "PUBLICATION_RULE")

    def test_legacy_controls_replay_without_training(self):
        for path in (lane.CONTROL, "janus_model/receipts/training-49078977940.json"):
            obj, gate, raw_hash = lane.receipt(lane.LEGACY_CUTOFF, path)
            self.assertEqual(gate, obj["promotion_gate"])
            self.assertEqual(len(raw_hash), 64)

    def test_cutoff_or_readded_receipt_path_rejected(self):
        seen = lane.cutoff_paths()
        self.assertIn(lane.CONTROL, seen)
        with self.assertRaisesRegex(ValueError, "RECEIPT_PATH_ALREADY_PUBLISHED"):
            lane.claim_new_path(lane.CONTROL, seen)
        # Negative unit test only: a path not in this actual cutoff tree.
        fresh = "janus_model/receipts/training-999999999999999999.json"
        self.assertNotIn(fresh, seen)
        lane.claim_new_path(fresh, seen)
        with self.assertRaisesRegex(ValueError, "RECEIPT_PATH_ALREADY_PUBLISHED"):
            lane.claim_new_path(fresh, seen)

    def test_real_receipt_contract_and_anchor_mutations_rejected(self):
        obj, _, _ = lane.receipt(lane.LEGACY_CUTOFF, lane.CONTROL)
        lane.verify_receipt_contract(obj)
        for field, reason in (("evaluation_contract_sha256", "RECEIPT_EVAL_CONTRACT"),
                              ("anchor_sha256", "RECEIPT_ANCHOR")):
            changed = copy.deepcopy(obj)
            changed[field] = "0" * 64
            with self.assertRaisesRegex(ValueError, reason):
                lane.verify_receipt_contract(changed)
        changed = copy.deepcopy(obj)
        changed["evaluation_contract"]["anchor"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "RECEIPT_EVAL_IDENTITY"):
            lane.verify_receipt_contract(changed)

    def test_historical_six_not_reclassified(self):
        path = "demiurge/conductor/state/EPISTEMIC_ASSIMILATION_R2/50782016200-1.json"
        raw = lane.git("show", f"{lane.CUTOFF}:{path}")
        self.assertEqual(raw, Path(path).read_bytes())
        self.assertEqual(lane.text("rev-parse", f"{lane.CUTOFF}:{path}"),
                         "0b25314bea0b27ce59ef813630c5328ec2ea1d8c")
        record = json.loads(raw)
        self.assertTrue(lane.verified(record))
        self.assertEqual(record["sha256"], "51e577ad93240a50ca38352c47e8dfd8ad4500d87eb4240e7bbf922fb1c27606")
        self.assertEqual(len(record["groups"]), 6)
        self.assertFalse(record["training_admitted"])
        self.assertFalse(record["independent_exam"])


if __name__ == "__main__":
    unittest.main()
