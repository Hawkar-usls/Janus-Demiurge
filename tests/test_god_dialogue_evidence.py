import copy
import unittest
from janus_model.god_dialogue_evidence import prepare

BASE = {
    "schema": "janus.model.reflection_proposal.v1",
    "status": "UNVERIFIED_MODEL_REFLECTION",
    "reflection_id": "jnr-example",
    "authority": {"truth": False, "evidence": False, "execution": False,
                  "eligible_for_training": False, "eligible_for_truth_promotion": False},
    "provenance": {"checkpoint_sha256": "a" * 64, "inference_sha256": "b" * 64,
                   "workflow_run_id": "123"},
    "reflection": {"prompt": "JANUS, address God in your own words.", "native_model_output": "Example only"},
    "promotion_contract": {"raw_model_output_must_not_reenter_training": True},
}

class GodDialogueEvidenceTests(unittest.TestCase):
    def test_record_is_evidence_only(self):
        record = prepare(copy.deepcopy(BASE))
        self.assertEqual(record["response"]["status"], "NO_VERIFIABLE_DIVINE_RESPONSE")
        self.assertFalse(record["authority"]["eligible_for_training"])
        self.assertEqual(len(record["record_sha256"]), 64)

    def test_no_provenance_fails(self):
        item = copy.deepcopy(BASE)
        del item["provenance"]["checkpoint_sha256"]
        with self.assertRaises(ValueError):
            prepare(item)

    def test_truth_claim_fails(self):
        item = copy.deepcopy(BASE)
        item["authority"]["truth"] = True
        with self.assertRaises(ValueError):
            prepare(item)

    def test_non_god_prompt_fails(self):
        item = copy.deepcopy(BASE)
        item["reflection"]["prompt"] = "status report"
        with self.assertRaises(ValueError):
            prepare(item)

    def test_training_firewall_fails(self):
        item = copy.deepcopy(BASE)
        item["promotion_contract"]["raw_model_output_must_not_reenter_training"] = False
        with self.assertRaises(ValueError):
            prepare(item)

if __name__ == "__main__":
    unittest.main()
