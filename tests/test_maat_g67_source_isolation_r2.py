import unittest
from tools.maat_g67_source_isolation_r2 import ROLES, check

def row(source,group):
    return dict(source_id=source,source_version="v1",content_sha256=("a" if source=="a" else "b")*64,
                semantic_group_sha256=group*64,family="workflow",captured_at_utc="2026-12-24T00:00:00Z")
class IsolationTests(unittest.TestCase):
    def test_missing_manifest_holds(self):
        self.assertIn("INVALID_MANIFEST_SCHEMA",check(None))
    def test_overlap_detected(self):
        m=dict(schema="janus.maat.g67.isolation_manifest.r2",candidate_sha256="c"*64,
               frozen_before_scoring=True,partitions={role:[row("a","a")] for role in ROLES})
        self.assertTrue(any(x.startswith("CROSS_PARTITION_OVERLAP") for x in check(m)))
    def test_incomplete_partitions_hold(self):
        m=dict(schema="janus.maat.g67.isolation_manifest.r2",candidate_sha256="c"*64,
               frozen_before_scoring=True,partitions={"training":[row("a","a")]})
        self.assertIn("PARTITIONS_INCOMPLETE",check(m))
if __name__=="__main__":
    unittest.main()
