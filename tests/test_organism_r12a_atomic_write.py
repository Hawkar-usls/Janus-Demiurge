import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from tools import key_atomic_write as w
from tools.algorithmic_r27_publish import collect
from tools.key_cat_log_daily import canon, sha

def err(code):
    return HTTPError("https://api.github.com/", code, "mock", None, None)

class FakeGit:
    def __init__(self, race=False):
        self.head = "a"*40
        self.trees = {"b"*40: {}}
        self.commits = {self.head: ("b"*40, None)}
        self.blobs = {}
        self.race = race
        self.serial = 0
        self.updates = []
    def new(self):
        self.serial += 1
        return f"{self.serial:040x}"
    def __call__(self, path, method="GET", body=None):
        if path == w.REF:
            return {"object": {"sha": self.head}}
        if path.startswith("/git/commits/"):
            return {"tree": {"sha": self.commits[path.rsplit("/",1)[1]][0]}}
        if path.startswith("/contents/"):
            name, ref = path[len("/contents/"):].split("?ref=")
            tree = self.trees[self.commits[ref][0]]
            if name not in tree: raise err(404)
            h = tree[name]
            return {"type":"file","sha":h,"encoding":"base64","content":base64.b64encode(self.blobs[h]).decode()}
        if path == "/git/blobs":
            raw = base64.b64decode(body["content"])
            h = w.blob_id(raw); self.blobs[h] = raw
            return {"sha":h}
        if path == "/git/trees":
            tree = dict(self.trees[body["base_tree"]])
            tree.update({v["path"]:v["sha"] for v in body["tree"]})
            h = self.new(); self.trees[h] = tree
            return {"sha":h}
        if path == "/git/commits":
            h = self.new()
            self.commits[h] = (body["tree"],body["parents"][0])
            return {"sha":h}
        if path == w.UPDATE:
            assert method == "PATCH" and body["force"] is False
            if self.race:
                self.race = False
                raw = b"other writer"; blob = w.blob_id(raw); self.blobs[blob] = raw
                tree = dict(self.trees[self.commits[self.head][0]])
                tree["key-history/metabolism/other.json"] = blob
                t = self.new(); self.trees[t] = tree
                h = self.new(); self.commits[h] = (t,self.head); self.head = h
            h = body["sha"]
            if self.commits[h][1] != self.head: raise err(422)
            self.head = h; self.updates.append(h)
            return {"object":{"sha":h}}
        raise AssertionError(path)
    def files(self):
        return self.trees[self.commits[self.head][0]]

class AtomicContracts(unittest.TestCase):
    def setUp(self):
        self.files = {"key-history/metabolism/one.json": b"one", "key-history/metabolism/two.json": b"two"}
    def test_one_commit_for_all_files(self):
        g = FakeGit()
        r = w.publish(self.files, "mock", g)
        self.assertEqual(r["files"], 2)
        self.assertEqual(len(g.updates), 1)
        self.assertEqual(set(g.files()), set(self.files))
    def test_concurrent_writer_preserved(self):
        g = FakeGit(race=True)
        r = w.publish(self.files, "mock", g)
        self.assertEqual(r["attempts"], 2)
        self.assertEqual(len(g.updates), 1)
        self.assertIn("key-history/metabolism/other.json",g.files())
        self.assertTrue(set(self.files)<=set(g.files()))
    def test_replay_has_no_second_write(self):
        g = FakeGit()
        w.publish(self.files,"mock",g)
        self.assertEqual(w.publish(self.files,"mock",g)["status"],"ALREADY_PRESENT")
        self.assertEqual(len(g.updates),1)
    def test_collision_fails_closed(self):
        g = FakeGit()
        w.publish(self.files,"mock",g)
        bad = dict(self.files); bad["key-history/metabolism/one.json"] = b"changed"
        with self.assertRaisesRegex(ValueError,"IMMUTABLE_CONTENT_COLLISION"):
            w.publish(bad,"mock",g)
        self.assertEqual(len(g.updates),1)
    def test_reservation_and_mutable_path_rejected(self):
        for path in ("key-history/reservations/test.json","../main.json","key-history/genome-vault/not-a-pin.pt"):
            with self.assertRaises(ValueError): w.publish({path:b"x"},"mock",FakeGit())
    def test_weight_identity(self):
        raw = b"weights"; h = hashlib.sha256(raw).hexdigest()
        g = FakeGit()
        w.publish({"key-history/genome-vault/"+h+".pt":raw},"mock",g)
        with self.assertRaisesRegex(ValueError,"WEIGHT_PIN"):
            w.publish({"key-history/genome-vault/"+h+".pt":b"wrong"},"mock",g)
    def test_bad_ref_update_not_retried_without_parent_change(self):
        g = FakeGit()
        def reject(path,method="GET",body=None):
            if path == w.UPDATE: raise err(422)
            return g(path,method,body)
        with self.assertRaises(HTTPError): w.publish(self.files,"mock",reject)
        self.assertEqual(g.files(),{})
    def test_two_runtime_validation_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = "a"*40; rid = "123"
            for runtime in ("3.11","3.12"):
                d = root/runtime/"atomic"; d.mkdir(parents=True)
                suffix = runtime.replace(".","-")+"-"+rid
                rows = []
                def store(name,doc):
                    doc["receipt_sha256"] = sha(doc)
                    (d/name).write_bytes(canon(doc)+b"\n")
                for part,n in (("fit",320),("cal",240),("test",480)):
                    part_rows = [{"i":i} for i in range(n)]; rows.extend(part_rows)
                    store("algorithmic-r27-"+part+"-"+suffix+".json",{"schema":"janus.i0.r27.profiles.v1","runtime":runtime,"split":part,"rows":part_rows})
                store("algorithmic-r27-"+suffix+".json",{"schema":"janus.algorithmic.r27.homeostasis.v1","runtime":runtime,"run_id":rid,"source_commit":source,"profile_sha256":sha(rows),"oracle_agreement":1040,"gateway_checks":480,"fit":320,"calibration":240,"holdout":480,"home":False,"independent_snap":False,"gs_delta":None,"provider_calls":0,"paid_budget":0})
            self.assertEqual(len(collect(root,rid,source)),8)
            with self.assertRaisesRegex(ValueError,"EXAM_OR_AUTHORITY"): collect(root,rid,"c"*40)
            p = root/"3.12"/"atomic"/"algorithmic-r27-fit-3-12-123.json"
            p.write_bytes(p.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"RECEIPT_HASH"): collect(root,rid,source)

if __name__ == "__main__": unittest.main()
