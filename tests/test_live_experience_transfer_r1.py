import unittest
from tools.conductor_live_experience_transfer_r1 import eligible,source_order,unique_cohort,admission,utc

class CrossOrganPolicyTests(unittest.TestCase):
    # Software-policy fixtures only; no generated training/exam data.
    def run_row(self,id,date,conclusion="success",repo="Hawkar-usls/AIFC"):
        return {"id":id,"created_at":date,"run_attempt":1,"head_branch":"main","status":"completed",
                "conclusion":conclusion,"path":".github/workflows/test.yml",
                "repository":{"full_name":repo},"head_repository":{"full_name":repo}}
    def test_strict_future_boundary(self):
        cut=utc("2026-12-14T08:00:00Z");repo="Hawkar-usls/AIFC"
        self.assertFalse(eligible(self.run_row(1,"2026-12-14T08:00:00Z"),repo,cut))
        self.assertTrue(eligible(self.run_row(2,"2026-12-14T08:00:01Z"),repo,cut))
    def test_scope_and_no_failure_preference(self):
        cut=utc("2026-12-14T08:00:00Z");repo="Hawkar-usls/AIFC"
        rows=[self.run_row(i,"2026-12-14T08:00:0"+str(i)+"Z","failure" if i==1 else "success") for i in range(1,6)]
        self.assertEqual([r["id"] for r in source_order(rows,repo,cut,set())],[5,4,3,2])
        self.assertFalse(eligible(rows[0],"Hawkar-usls/Hrain",cut))
    def test_known_source_not_replayed(self):
        repo="Hawkar-usls/AIFC";cut=utc("2026-12-14T08:00:00Z")
        self.assertEqual(source_order([self.run_row(1,"2026-12-14T08:00:01Z")],repo,cut,{(repo,1,1)}),[])
    def test_duplicates_cannot_satisfy_gate(self):
        row={"root":"a","repository":"A","feature_key":"x","target":"failure"}
        self.assertFalse(admission(unique_cohort([{"root":"a","created_at":"2026-12-14","rows":[row]*100}]))["ready"])
    def test_class_and_organ_gate(self):
        rows=[{"root":str(i),"repository":str(i%3),"feature_key":str(i),"target":"failure" if i<6 else "success"} for i in range(12)]
        self.assertTrue(admission(rows)["ready"])
        self.assertFalse(admission([dict(r,repository="one") for r in rows])["ready"])
