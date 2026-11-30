import json
import tempfile
import unittest
from pathlib import Path
from tools.beacon_causal_trace import identity,build,confirm
from tools.beacon_atomic_cas import hashes,FILES
from tools.beacon_external_receiver import check,seal
from tools.beacon_sensory_feedback import advance
from tools.beacon_external_receiver import process
from test_beacon_atomic_cas import empty,next_bundle
from test_beacon_wake_gate import event,MESH,REPO,MAIN

CTX={"GITHUB_RUN_ID":"900","GITHUB_RUN_ATTEMPT":"1","GITHUB_SHA":"a"*40}
HEAD="b"*40
def wake(flags=None):
    p=event(MESH)
    p["workflow_run"].update(run_attempt=1,head_sha="c"*40)
    return identity("workflow_run",p,REPO,MAIN,flags or {},CTX)
def blob(v):
    return {k:json.dumps(z).encode() for k,z in zip(FILES,v)}
def manifest(b,a):
    return {"schema":"janus.beacon.cas.v1","parent":HEAD,"before":hashes(b),"after":hashes(a),"run":CTX}

class Causal(unittest.TestCase):
    def test_parent_identity(self):
        t=wake()
        self.assertEqual(t["parent_run"]["id"],123)
        self.assertEqual(t["parent_run"]["attempt"],1)
        self.assertEqual(t["parent_run"]["sha"],"c"*40)
        self.assertEqual(t["child"]["id"],900)
        self.assertEqual(t["source"],"MESH_SCHEDULE")
    def test_invalid_attempt_sha_self(self):
        for k,v in (("run_attempt",0),("head_sha","bad"),("id",900)):
            p=event(MESH);p["workflow_run"].update(run_attempt=1,head_sha="c"*40);p["workflow_run"][k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):
                identity("workflow_run",p,REPO,MAIN,{},CTX)
    def test_pause_snapshot_change(self):
        self.assertEqual(wake()["pause_semantics"],"JOB_CONTEXT_SNAPSHOT_NOT_LIVE_INTERLOCK")
        for k in ("SENTINEL_PAUSED","ESSENCE_EVOLUTION_PAUSED","ESSENCE_PULSE_PAUSED"):
            with self.assertRaisesRegex(ValueError,"PAUSED"):wake({k:"true"})
    def test_candidate_and_publish(self):
        with tempfile.TemporaryDirectory() as d:
            b=blob(empty());a=blob(next_bundle(empty(),Path(d),1));m=manifest(b,a)
            t=build(wake(),b,a,m,HEAD,CTX)
            self.assertEqual(t["decision"],"CANDIDATE")
            self.assertEqual(t["new_uuids"],["00000000-0000-0000-0000-000000000001"])
            self.assertIsNone(t["effective_roots"])
            p=confirm(t,"d"*40,[HEAD],a,m)
            self.assertEqual(p["effective_roots"],t["candidate_roots"])
            self.assertEqual(p["trace_sha256"],t["sha256"])
            self.assertEqual(p["published_commit"],"d"*40)
            with self.assertRaisesRegex(ValueError,"COMMIT_PARENT"):confirm(t,"d"*40,["e"*40],a,m)
            bad=dict(a);bad["report.json"]+=b" "
            with self.assertRaisesRegex(ValueError,"COMMIT_CONTENT"):confirm(t,"d"*40,[HEAD],bad,m)
    def test_noop_preserves_effective_roots(self):
        old=empty();b=blob(old)
        s,r=process([],[],old[0]);f,fr=advance(old[2],s,100020)
        a=blob((s,r,f,fr));m=manifest(b,a)
        t=build(wake(),b,a,m,HEAD,CTX)
        self.assertEqual(t["decision"],"NOOP")
        self.assertEqual(t["new_uuids"],[])
        self.assertEqual(t["effective_roots"],t["before_roots"])
        with self.assertRaisesRegex(ValueError,"NOT_CANDIDATE"):confirm(t,"d"*40,[HEAD],a,m)
    def test_manifest_tamper(self):
        b=blob(empty());m=manifest(b,b);m["parent"]="e"*40
        with self.assertRaisesRegex(ValueError,"CAS_BINDING"):build(wake(),b,b,m,HEAD,CTX)

    def test_manual_mesh_job_skip(self):
        w=Path(".github/workflows/beacon-external-receiver.yml").read_text()
        self.assertIn("github.event.workflow_run.workflow_id != 419242542",w)
        self.assertIn("github.event.workflow_run.event == 'schedule' || github.event.workflow_run.event == 'workflow_run'",w)
        p=event(MESH,"workflow_dispatch")
        p["workflow_run"].update(run_attempt=1,head_sha="c"*40)
        with self.assertRaisesRegex(ValueError,"UNTRUSTED_COMPLETION"):
            identity("workflow_run",p,REPO,MAIN,{},CTX)
