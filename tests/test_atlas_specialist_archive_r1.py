import unittest
from tools.atlas_kenshi_specialist_archive_r1 import classify,elites
class ArchiveTests(unittest.TestCase):
    def test_specialty(self):
        self.assertEqual(classify({"SCOUT_GENESIS_17":1.,"SCOUT_HRAIN_02":2.,"anchor":1.})[0],"GENESIS")
        self.assertEqual(classify({"SCOUT_GENESIS_17":2.,"SCOUT_HRAIN_02":1.,"anchor":1.})[0],"HRAIN")
    def test_keep_best_per_cell(self):
        a=[{"id":"a","cell":"GENESIS","quality":.2},{"id":"b","cell":"GENESIS","quality":.3},{"id":"c","cell":"HRAIN","quality":.1}]
        self.assertEqual({k:v["id"] for k,v in elites(a).items()},{"GENESIS":"b","HRAIN":"c"})
        self.assertEqual(len(a),3)
    def test_missing(self):
        with self.assertRaises(ValueError):classify({"anchor":1.})
