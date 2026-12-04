import unittest,json
from pathlib import Path
from tools.steam_observatory_r1 import coverage_bounds,weight_gib,prequential
class Exam(unittest.TestCase):
    def test_snapshot(self):
        d=json.loads(Path("protocol/STEAM_HARDWARE_2026_11.json").read_text())
        self.assertEqual(d["month"],"2026-11")
        self.assertEqual(coverage_bounds(d["vram_pct"],8)["lower_pct"],"63.78")
    def test_bounds(self):
        self.assertEqual(coverage_bounds({"4":20,"8":40,"16":10},8),{"lower_pct":"50","upper_pct":"80","unknown_pct":"30","kind":"capacity_only_not_compatibility"})
    def test_overfull(self):
        with self.assertRaises(ValueError):coverage_bounds({"4":60,"8":60},8)
    def test_duplicate(self):
        with self.assertRaises(ValueError):coverage_bounds({"04":20,"4":20},8)
    def test_nan(self):
        with self.assertRaises(ValueError):coverage_bounds({"8":float("nan")},8)
    def test_weight(self):
        self.assertAlmostEqual(weight_gib(7_000_000_000,4),3.259629,places=5)
    def test_insufficient(self):
        self.assertEqual(prequential([])["status"],"HOLD_INSUFFICIENT_HISTORY")
    def rows(self):
        return [{"appid":730,"observed_at":f"2026-12-01T{i:02}:00:00+00:00","players":100+i} for i in range(8)]
    def test_prequential(self):
        p=prequential(self.rows());self.assertEqual(p["n"],5);self.assertEqual(p["persistence_mae"],1);self.assertEqual(p["mean3_mae"],2);self.assertFalse(p["production_admission"])
    def test_irregular(self):
        r=self.rows();r[-1]["observed_at"]="2026-12-01T09:00:00+00:00";self.assertEqual(prequential(r)["status"],"HOLD_IRREGULAR_CADENCE")
    def test_mixed(self):
        r=self.rows();r[-1]["appid"]=440
        with self.assertRaises(ValueError):prequential(r)
if __name__=="__main__":unittest.main()
