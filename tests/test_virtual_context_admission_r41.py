import unittest
from janus_model.virtual_context_admission_r41 import chains,verify_edge
class Admission(unittest.TestCase):
    def test_two_hop_no_cycle(self):
        by={k:{"sizeBytes":10,"path":k+".json"} for k in "abc"}
        e=[{"sourceId":a,"targetId":b} for a,b in [("a","b"),("b","c"),("b","a")]]
        r=chains(e,by)
        self.assertTrue(r)
        self.assertTrue(all(len({x["sourceId"],x["targetId"],y["targetId"]})==3 for x,y in r))
    def test_exclude_holdout(self):
        by={k:{"sizeBytes":10,"path":k+".json"} for k in ["a","b","holdout"]}
        self.assertFalse(chains([{"sourceId":"a","targetId":"b"},{"sourceId":"b","targetId":"holdout"}],by))
    def test_source_pointer_binding(self):
        e={"sourceId":"a","targetId":"b","sourceSha256":"x","sourceGitBlobSha":"y","jsonPointer":"/ref","authoredUrl":"url","referenceMode":"test"}
        p={"sha256":"x","gitBlobSha":"y"}
        self.assertEqual(verify_edge(e,{},{"ref":"url"},p,lambda d,k:d[k[1:]])["target"],"b")
        with self.assertRaises(ValueError):verify_edge(e,{},{"ref":"other"},p,lambda d,k:d[k[1:]])
