import unittest
from tools.desert_rose_context_spine_r13 import build

BASE = {"main_sha":"a"*40,"context_manifest_sha":"b"*40,"generation":66,"records":[{"kind":"candidate","repository":"Hawkar-usls/Janus-Demiurge","source":"actions/runs/51458053365","source_sha":"c"*64,"status":"HOLD","summary":"G67 historical candidate requires independent MAAT"}]}
class TestDesertRoseContextSpine(unittest.TestCase):
    def test_handoff_has_no_training_authority(self):
        x=build(BASE)
        self.assertFalse(x["training_admission"])
        self.assertFalse(x["production_authority"])
        self.assertEqual(x["candidate_status"],"HOLD")
        self.assertEqual(x["external_ai_calls"],0)
    def test_duplicate_rejected(self):
        x=dict(BASE,records=BASE["records"]*2)
        with self.assertRaisesRegex(ValueError,"DUPLICATE_EVIDENCE"): build(x)
    def test_secret_pattern_rejected(self):
        r=dict(BASE["records"][0],summary="bearer abc")
        with self.assertRaisesRegex(ValueError,"POSSIBLE_SECRET"): build(dict(BASE,records=[r]))
    def test_unknown_not_labeled(self):
        r=dict(BASE["records"][0],status="UNKNOWN")
        x=build(dict(BASE,records=[r]))
        self.assertEqual(x["records"][0]["status"],"UNKNOWN")
        self.assertEqual(x["training_proposal"]["observations"],0)
    def test_nonpublic_repo_rejected(self):
        r=dict(BASE["records"][0],repository="private/secret")
        with self.assertRaisesRegex(ValueError,"UNAPPROVED_SOURCE"): build(dict(BASE,records=[r]))
if __name__=="__main__": unittest.main()
