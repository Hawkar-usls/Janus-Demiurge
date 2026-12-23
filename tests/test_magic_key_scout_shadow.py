import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from magic_key_scout_shadow import run_shadow

class MagicKeyScoutShadowTests(unittest.TestCase):
    def test_real_scout_parser_with_adversarial_json(self):
        report=run_shadow()
        self.assertTrue(report["all_pass"],report)
        self.assertEqual(len(report["cases"]),6)
        self.assertEqual(sum(x["model_status"]=="AVAILABLE" for x in report["cases"]),1)
        self.assertTrue(all(x["tool_calls_executed"]==0 and x["state_mutations"]==0
                            for x in report["cases"]))
if __name__=="__main__":
    unittest.main()
