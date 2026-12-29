"""No fabricated event data: structural tests only."""
import json
import tempfile
import unittest
from pathlib import Path
from tools.future_observer_r1 import canonical, digest, load, write_new

class ObserverReceiptTests(unittest.TestCase):
    def test_canonical_digest_stable(self):
        self.assertEqual(digest(canonical({"b": 2, "a": 1})),
                         digest(canonical({"a": 1, "b": 2})))
    def test_append_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "receipt.json"
            write_new(p, {"a": 1})
            with self.assertRaises(FileExistsError):
                write_new(p, {"a": 2})
            self.assertEqual(load(p)[0], {"a": 1})
    def test_invalid_json_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text("{")
            with self.assertRaises(json.JSONDecodeError):
                load(p)

if __name__ == "__main__":
    unittest.main()
