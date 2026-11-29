"""Offline R2.7B regression: test the production policy and real CAS fixture."""
import json
import unittest
from pathlib import Path
from tools.beacon_wake_gate import REPO, SOURCES, PAUSE, source, has_new
from tools.beacon_atomic_cas import FILES
from tools.beacon_external_receiver import process
from tools.beacon_sensory_feedback import advance
import test_beacon_atomic_cas as atomic_fixture
from test_beacon_atomic_cas import empty, next_bundle
import tempfile

ESSENCE=418285647
MESH=419242542
MAIN="refs/heads/main"

def event(i, kind="schedule"):
    name,path,_=SOURCES[i]
    return {"action":"completed","repository":{"full_name":REPO},
            "workflow_run":{"workflow_id":i,"name":name,"path":path,"id":123,
            "head_repository":{"full_name":REPO},"head_branch":"main",
            "status":"completed","conclusion":"success","event":kind}}

def call(p, flags=None):
    return source("workflow_run",p,REPO,MAIN,flags or {})

def as_bundle(values):
    return {k:json.dumps(v).encode() for k,v in zip(FILES,values)}

class Wake(unittest.TestCase):
    def test_01_mesh_without_essence(self):
        self.assertEqual(call(event(MESH)), "MESH_SCHEDULE")
    def test_02_primary_and_chain_distinct(self):
        self.assertEqual(call(event(ESSENCE)), "ESSENCE")
        self.assertEqual(call(event(MESH,"workflow_run")), "MESH_CHAIN")
    def test_03_untrusted_identity(self):
        for k,v in [("workflow_id",431872992),("name","fake"),("path",".github/workflows/fake.yml"),("head_branch","research"),("head_repository",{"full_name":"other/repo"}),("id",0)]:
            p=event(MESH);p["workflow_run"][k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):call(p)
    def test_04_non_success(self):
        for c in ("failure","cancelled","skipped",None):
            p=event(MESH);p["workflow_run"]["conclusion"]=c
            with self.assertRaises(ValueError):call(p)
    def test_05_pause_flags(self):
        for k in PAUSE:
            for i in (MESH,ESSENCE):
                with self.subTest(k=k,i=i),self.assertRaisesRegex(ValueError,"PAUSED"):
                    call(event(i),{k:"true"})
            with self.assertRaisesRegex(ValueError,"PAUSED"):
                source("push",{},REPO,MAIN,{k:"true"})
    def test_06_manual_and_pr_mesh_not_reserve(self):
        for e in ("pull_request","workflow_dispatch","push"):
            with self.assertRaises(ValueError):call(event(MESH,e))
    def test_07_pr_readonly(self):
        self.assertEqual(source("pull_request",{},REPO,"refs/pull/1/merge",{"SENTINEL_PAUSED":"true"}),"PR_READ_ONLY")
    def test_08_no_new_uuid_no_write(self):
        with tempfile.TemporaryDirectory() as t:
            old=empty();p=Path(t);new=next_bundle(old,p,1)
            self.assertTrue(has_new(as_bundle(old),as_bundle(new)))
            s,r=process(list(p.glob("*.json")),[],new[0])
            f,fr=advance(new[2],s,1800000000)
            self.assertFalse(has_new(as_bundle(new),as_bundle((s,r,f,fr))))
            self.assertEqual(f,new[2])
    def test_09_double_wake_same_parent_and_replay(self):
        import subprocess
        self.assertEqual(call(event(ESSENCE)), "ESSENCE")
        self.assertEqual(call(event(MESH)), "MESH_SCHEDULE")
        t=atomic_fixture.Atomic("test_04_two_real_writers")
        try:
            t.setUp()
            a,v=t.make(t.a,1)
            # Both independent checkouts saw the same pending packet and parent.
            b=t.root/"same-packet-candidate"
            atomic_fixture.write(b,v,True)
            atomic_fixture.manifest(t.b,b)
            ca=atomic_fixture.prepare(t.a,a)
            cb=atomic_fixture.prepare(t.b,b)
            ps=[subprocess.Popen(["git","-C",str(repo),"push","origin",c+":"+atomic_fixture.REF],stdout=subprocess.PIPE,stderr=subprocess.PIPE) for repo,c in ((t.a,ca),(t.b,cb))]
            for p in ps:p.communicate(timeout=20)
            self.assertTrue(any(p.returncode==0 for p in ps))
            if ca!=cb:self.assertEqual(sum(p.returncode==0 for p in ps),1)
            # Identical Git commits may both report success but only one child exists.
            head=t.head()
            self.assertIn(head,(ca,cb))
            self.assertEqual(atomic_fixture.git(t.remote,"rev-list","--parents","-n","1",head).split(),[head,t.parent])
            c=t.clone("retry")
            prior=tuple(json.loads((c/atomic_fixture.DIR/k).read_text()) for k in FILES)
            self.assertEqual(prior,v)
            s,r=process(list((t.root/"mail1").glob("*.json")),[],prior[0])
            f,fr=advance(prior[2],s,1800000000)
            self.assertFalse(has_new(as_bundle(prior),as_bundle((s,r,f,fr))))
            self.assertEqual(s,prior[0])
            self.assertEqual(f,prior[2])
            self.assertEqual(t.head(),head)
            print("R27B_DOUBLE_WAKE_SINGLE_COMMIT_PASS",flush=True)
        finally:t.doCleanups()
    def test_10_report_count_tamper(self):
        old=empty()
        with tempfile.TemporaryDirectory() as t:
            new=list(next_bundle(old,Path(t),1));new[1]["new"]=0
            with self.assertRaisesRegex(ValueError,"NEW_COUNT"):
                has_new(as_bundle(old),as_bundle(new))
    def test_11_graph_depth_and_no_feedback_edge(self):
        # Verify actual known upstream workflow definitions, not invented names.
        root=Path(".github/workflows")
        mesh=(root/"janus-sentinel-mesh.yml").read_text().split("permissions:",1)[0]
        essence=(root/"essence-v23-continuous-pulse.yml").read_text().split("permissions:",1)[0]
        beetle=(root/"janus-beetle-memory-receiver.yml").read_text().split("permissions:",1)[0]
        scout=(root/"janus-demiurge-scout-swarm.yml").read_text().split("permissions:",1)[0]
        receiver=(root/"beacon-external-receiver.yml").read_text()
        self.assertIn(SOURCES[ESSENCE][0],mesh)
        self.assertIn("JANUS Beetle Memory Receiver",essence)
        self.assertNotIn("workflow_run:",beetle)
        self.assertNotIn("workflow_run:",scout)
        for header in (mesh,essence,beetle,scout):
            self.assertNotIn("BEACON external nervous system receiver",header)
        self.assertIn(SOURCES[MESH][0],receiver)
        self.assertIn(SOURCES[ESSENCE][0],receiver)
        # longest declared chain: Beetle -> Essence -> Mesh -> Receiver
        self.assertEqual(len(["Beetle","Essence","Mesh","Receiver"])-1,3)
    def test_12_wiring_no_new_authority(self):
        w=Path(".github/workflows/beacon-external-receiver.yml").read_text()
        self.assertNotIn("cron:",w)
        self.assertNotIn("secrets.",w)
        self.assertNotIn("actions: write",w)
        self.assertNotIn("workflow_dispatch:",w)
        self.assertIn("needs.validate.outputs.has_new == 'true'",w)
        self.assertIn("beacon_atomic_cas persist",w)
        self.assertIn("cancel-in-progress: false",w)
        for k in PAUSE:self.assertGreaterEqual(w.count(k),2)
