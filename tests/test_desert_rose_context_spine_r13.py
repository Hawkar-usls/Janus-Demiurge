import unittest
from tools.desert_rose_context_spine_r13 import build
from tools.desert_rose_r13_conductor_adapter import adapt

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
    def test_existing_rose_adapter_is_read_only(self):
        rose={"schema":"janus.desert_rose.homeostasis.v1","authority_delta":0,"write_count":0,"external_ai_calls":0,
              "manifest_sha":"b"*40,"repositories":[{"repository":"Hawkar-usls/Janus-Demiurge","head_sha":"a"*40},
                {"repository":"other/private","head_sha":"c"*40}]}
        x=adapt(rose,"a"*40)
        self.assertEqual(len(x["records"]),1)
        self.assertEqual(x["records"][0]["status"],"UNKNOWN")
        self.assertFalse(x["training_admission"])
    def test_existing_rose_adapter_rejects_write_authority(self):
        rose={"schema":"janus.desert_rose.homeostasis.v1","authority_delta":1,"write_count":0,"external_ai_calls":0}
        with self.assertRaisesRegex(ValueError,"INVALID_DESERT_ROSE_SOURCE"): adapt(rose,"a"*40)
if __name__=="__main__": unittest.main()
