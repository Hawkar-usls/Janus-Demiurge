import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools.registry_adaptive_curriculum import choose_budget, select_sources, load_feedback


class RegistryCurriculumTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.resources = {"memory_available_bytes": 8 * 1024**3,
                          "disk_available_bytes": 8 * 1024**3,
                          "memory_measured": True}
        self.receipt = {"steps": 240, "config": {"context_length": 128}}

    def source(self, name, body):
        p = self.root / name
        p.write_bytes(body)
        return {"path": name, "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}

    def select(self, rows, history=None, receipt=None, resources=None):
        return select_sources(self.root, rows, self.root, lambda x: x,
                              history or {}, receipt or self.receipt,
                              resources or self.resources)

    def test_resource_and_dose_adaptation(self):
        total = 150_000_000
        big, _ = choose_budget(total, total, self.resources, self.receipt)
        self.assertGreater(big, 2_000_000)
        low, _ = choose_budget(total, total,
                               {**self.resources, "memory_available_bytes": 96_000_000},
                               self.receipt)
        short, _ = choose_budget(total, total, self.resources, {**self.receipt, "steps": 12})
        self.assertLess(low, big)
        self.assertLess(short, big)
        self.assertLessEqual(low, 1_000_000)

    def test_complete_envelopes_dedup_and_fair_rotation(self):
        body = ("αизучение" * 20_000).encode()
        a = self.source("aaa.json", body)
        duplicate = self.source("duplicate.json", body)
        z = self.source("zzz.json", b'{"late":"priority"}')
        resources = {**self.resources, "memory_available_bytes": 96 * 50_000}
        one, records, old = self.select([a, duplicate, z], resources=resources)
        self.assertEqual(old["eligible_unique_train_sources"], 2)
        self.assertLessEqual(len(one.encode()), old["budget_bytes"])
        self.assertEqual(one.count("<JANUS_REGISTRY_RECORD "), one.count("</JANUS_REGISTRY_RECORD>"))
        self.assertEqual(len({r["sha256"] for r in records}), len(records))
        self.assertIn(z["sha256"], {r["sha256"] for r in records})
        self.assertNotIn("\ufffd", one)
        again, _, same = self.select([a, duplicate, z], resources=resources)
        self.assertEqual(again, one)
        self.assertEqual(same, old)
        new = self.source("zzzz-new.json", b'{"new":"new evidence"}')
        two, rows, next_state = self.select([a, duplicate, z, new], old, resources=resources)
        self.assertGreater(next_state["round"], old["round"])
        self.assertIn(new["sha256"], {r["sha256"] for r in rows})
        ra = next(r for r in records if r["sha256"] == a["sha256"])
        rb = next(r for r in rows if r["sha256"] == a["sha256"])
        self.assertEqual(rb["offered_utf8_start"], ra["offered_utf8_end"])
        self.assertNotIn("\ufffd", two)

    def test_feedback_requires_persisted_training_receipt(self):
        state = self.root / "state"
        receipts = self.root / "receipts"
        state.mkdir()
        receipts.mkdir()
        manifest = state / "manifest.json"
        model = state / "model.json"
        feedback = {"schema": "janus.adaptive_registry_curriculum.v1", "round": 3}
        manifest.write_text(json.dumps({"source_digest": "same", "adaptive_registry_curriculum": feedback}))
        model.write_text(json.dumps({"last_source_digest": "same",
                                     "last_training_receipt": "janus_model/receipts/training-1.json"}))
        self.assertEqual(load_feedback(manifest, model), ({}, {}))
        path = receipts / "training-1.json"
        path.write_text(json.dumps({"source_digest": "wrong", "status": "REJECTED", "steps": 12}))
        self.assertEqual(load_feedback(manifest, model), ({}, {}))
        real = {"source_digest": "same", "status": "REJECTED", "steps": 12}
        path.write_text(json.dumps(real))
        self.assertEqual(load_feedback(manifest, model), (feedback, real))

if __name__ == "__main__":
    unittest.main()
