import unittest
from tools.tachyon_experience_bridge_r1 import propose
from janus_model.extensions import temporal_address as t

class TestTachyonExperienceBridge(unittest.TestCase):
    def source(self):
        return t.seal({
            "schema": "janus.tachyon.terminal_attention.intake.r40.v1",
            "registry_commit": "a" * 40,
            "writer_head": "b" * 40,
            "writer_run": "123",
            "consumer_run": "456",
            "registry_path": "data/terminal-adaptive-attention/r40/123-1.json",
            "observation": {"validated_historical_samples": 1},
            "training_admission": False,
            "authority_delta": 0,
        })

    def test_proposal_is_fail_closed(self):
        r = propose(self.source())
        self.assertTrue(t.verified(r))
        self.assertEqual(r["status"], "PROPOSED_INDEPENDENT_REVIEW")
        self.assertIs(r["training_admitted"], False)
        self.assertIs(r["promotion_authority"], False)
        self.assertEqual(r["gradient_updates"], 0)
        self.assertEqual(r["source_writer_run"], "123")
        self.assertEqual(r["source_consumer_run"], "456")

    def test_writer_identity_mismatch_rejected(self):
        x = self.source()
        x["writer_run"] = "999"
        x = t.seal({k: v for k, v in x.items() if k != "sha256"})
        with self.assertRaises(ValueError):
            propose(x)

    def test_tamper_rejected(self):
        x = self.source()
        x["observation"]["validated_historical_samples"] = 2
        with self.assertRaises(ValueError):
            propose(x)

    def test_authority_escalation_rejected(self):
        x = self.source()
        x["training_admission"] = True
        x = t.seal({k: v for k, v in x.items() if k != "sha256"})
        with self.assertRaises(ValueError):
            propose(x)

    def test_missing_observation_rejected(self):
        x = self.source()
        x.pop("observation")
        x = t.seal({k: v for k, v in x.items() if k != "sha256"})
        with self.assertRaises(ValueError):
            propose(x)

if __name__ == "__main__":
    unittest.main()
