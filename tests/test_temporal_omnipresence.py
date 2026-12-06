import unittest
from janus_model.extensions import temporal_omnipresence as o
A="a"*64;B="b"*64;C="c"*64
def row(run,state,parent=A,claim="NOT_ESTABLISHED",candidate=None,scope="LIVE_ARCHIVE"):
    return {"run":run,"attempt":"1","scope":scope,"parent_checkpoint_sha256":parent,"candidate_checkpoint_sha256":candidate,"promotion_evidence":claim,"gate":"REJECTED","payload":"RECEIPT_ONLY","states":[{"id":state,"epoch":"0","parents":[]}]}
class Omnipresence(unittest.TestCase):
 def test_related_not_causal(self):
    r=o.index([row("1",A),row("2",B)],"NONE")
    self.assertEqual(r["summary"]["shared_parent_groups"],1);self.assertEqual(r["summary"]["weight_identity_matches"],0)
 def test_exact_promotion(self):
    r=o.index([row("1",A,claim="GIT_VERIFIED_PROMOTED",candidate=C),row("2",B,parent=C)],"NONE")
    self.assertEqual(r["summary"]["weight_identity_matches"],1)
 def test_report_not_promotion(self):
    r=o.index([row("1",A,claim="REPORTED_PROMOTED",candidate=C),row("2",B,parent=C)],"NONE")
    self.assertEqual(r["summary"]["weight_identity_matches"],0)
 def test_scope(self):
    r=o.index([row("1",A,scope="HISTORICAL_EXAM"),row("2",B)],"NONE");self.assertEqual(r["summary"]["live_attempts"],1);self.assertEqual(r["summary"]["exam_attempts"],1)
 def test_idempotence(self):
    a=row("1",A);self.assertEqual(o.index([a,a],"NONE")["summary"]["attempts"],1)
 def test_conflict(self):
    with self.assertRaisesRegex(ValueError,"ATTEMPT_CONFLICT"):o.index([row("1",A),row("1",B)],"NONE")
 def test_collision(self):
    with self.assertRaisesRegex(ValueError,"STATE_COLLISION"):o.index([row("1",A),row("2",A)],"NONE")
 def test_locator_no_authority(self):
    r=o.index([row("1",A)],"NONE");self.assertFalse(o.locate(r,A)["restore_authority"])
if __name__=="__main__":unittest.main()
