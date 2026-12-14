import unittest
from restored.monkey_evolution_archive_r1 import blob,snapshot,restore_snapshot
class EvolutionArchiveTests(unittest.TestCase):
    # Policy fixtures only, no synthetic repair evidence.
    def test_exact_bytes(self):
        raw=b"old"
        self.assertEqual(restore_snapshot(snapshot(raw,blob(raw))),raw)
    def test_mismatch(self):
        with self.assertRaises(ValueError):snapshot(b"new",blob(b"old"))
    def test_tamper(self):
        q=snapshot(b"old",blob(b"old"));q["bytes"]=2
        with self.assertRaises(ValueError):restore_snapshot(q)
