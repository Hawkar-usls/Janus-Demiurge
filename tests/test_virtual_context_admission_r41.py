import os
import sys
import unittest
from pathlib import Path
# Workflow supplies pinned upstream parser, not a copied or loosened regex.
sys.path.insert(0,str(Path(os.environ.get("HRAIN_TOOLS","_read_only/hrain/tools")).resolve()))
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
        url="https://github.com/Hawkar-usls/Hrain/blob/main/a.json"
        e={"sourceId":"a","targetId":"b","sourceSha256":"x","sourceGitBlobSha":"y","jsonPointer":"/ref","authoredUrl":url,"referenceMode":"BRANCH_MAIN_REBOUND_TO_SNAPSHOT"}
        p={"sha256":"x","gitBlobSha":"y"}
        t={"repository":"Hawkar-usls/Hrain","path":"a.json","sourceCommit":"a"*40}
        read=lambda d,k:d[k[1:]]
        for text in (url,"See "+url+" for details"):
            self.assertEqual(verify_edge(e,{},{"ref":text},p,read,t)["target"],"b")
        for text in ("other",url+".evil"):
            with self.assertRaises(ValueError):verify_edge(e,{},{"ref":text},p,read,t)
        with self.assertRaises(ValueError):verify_edge(e,{},{"ref":url},p,read,{**t,"path":"b.json"})
