import json
import unittest
from pathlib import Path
from tools.arcus_traceability_r1_1 import validate

class TraceabilityR11Tests(unittest.TestCase):
    def test_checked_in_matrix_passes(self):
        data=json.loads(Path("data/ARCUS_TRACEABILITY_R1_1.json").read_text(encoding="utf-8"))
        errors,summary=validate(data)
        self.assertEqual(errors,[])
        self.assertEqual(summary["records"],124)
        self.assertEqual(summary["implementation"]["PARTIAL"],8)
        self.assertEqual(summary["implementation"]["SPEC_ONLY"],83)
        self.assertEqual(summary["verification"]["PASS_MATH_ONLY"],56)
        self.assertEqual(summary["verification"]["HOLD"],2)
        self.assertEqual(summary["verification"]["NOT_TESTED"],66)

    def test_behavior_pass_without_maat_is_rejected(self):
        data=json.loads(Path("data/ARCUS_TRACEABILITY_R1_1.json").read_text(encoding="utf-8"))
        row=next(x for x in data["mechanics"] if x["id"]=="MECH-031")
        row["verification_status"]="PASS"
        row["scope"]="BEHAVIOR_ONLY"
        errors,_=validate(data)
        self.assertTrue(any("behavioral PASS" in e for e in errors))

    def test_math_pass_is_not_implementation(self):
        data=json.loads(Path("data/ARCUS_TRACEABILITY_R1_1.json").read_text(encoding="utf-8"))
        row=next(x for x in data["formulas"] if x["id"]=="F-037")
        self.assertEqual(row["implementation_status"],"SPEC_ONLY")
        self.assertEqual(row["scope"],"MATH_ONLY")
        self.assertEqual(row["verification_status"],"PASS")

if __name__=="__main__":
    unittest.main()
