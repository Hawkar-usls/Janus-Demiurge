import json
import tempfile
import unittest
from pathlib import Path
from tools.aura_akinator_markov_binding_r1 import inspect, evaluate_without_training

class BindingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paths = [root / f"{name}.json" for name in ("r32", "r35", "aura")]
        self.records = [
            {"authority": False, "sha256": "a" * 64, "run": "123", "parent": "p", "selected": "EVAL"},
            {"authority": False, "question_sha256": "a" * 64, "question_run": "123", "parent": "p"},
            {"project": "AURA Oracle", "maturity": "ACTIVE_PROTOTYPE"},
        ]
    def read(self):
        for path, obj in zip(self.paths, self.records):
            path.write_text(json.dumps(obj))
        return inspect(*self.paths)
    def test_real_source_contract_abstains(self):
        result = self.read()
        self.assertEqual(result["status"], "HOLD_UNCALIBRATED_LIKELIHOODS")
        self.assertEqual(evaluate_without_training(result)["new_gradient_updates"], 0)
        self.assertFalse(result["allocation_authorized"])
    def test_rejects_unmatched_question(self):
        self.records[1]["question_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            self.read()
    def test_rejects_unmatched_parent(self):
        self.records[1]["parent"] = "other"
        with self.assertRaises(ValueError):
            self.read()
    def test_rejects_authoritative_input(self):
        self.records[0]["authority"] = True
        with self.assertRaises(ValueError):
            self.read()
    def test_rejects_fake_aura_identity(self):
        self.records[2]["project"] = "other"
        with self.assertRaises(ValueError):
            self.read()

if __name__ == "__main__":
    unittest.main()
