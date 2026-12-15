"""Actual local Git races, crash-after-push and read-only receipt recovery.
All writes target fixture-owned bare repositories; never a GitHub remote.
"""
import copy
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from tools.beacon_atomic_cas import DIR, FILES, REF, bundle, git, manifest, prepare, publish
from tools.beacon_causal_trace import identity, build
from tools.beacon_external_receiver import seal
from tools.beacon_receipt_recovery import recover
from test_beacon_atomic_cas import Atomic
from test_beacon_wake_gate import event, MESH, REPO, MAIN

CTX={"GITHUB_RUN_ID":"900","GITHUB_RUN_ATTEMPT":"1","GITHUB_SHA":"a"*40}
CONTROL="pause.json"

def control(repo):
    v=json.loads((repo/CONTROL).read_text())
    if set(v)!={"epoch","paused"} or type(v["epoch"]) is not int or v["epoch"]<0 or type(v["paused"]) is not bool:
        raise ValueError("CONTROL")
    return v

def set_control(repo, paused, initial=False):
    old={"epoch":-1,"paused":True} if initial else control(repo)
    (repo/CONTROL).write_text(json.dumps({"epoch":old["epoch"]+1,"paused":paused})+"\n")
    git(repo,"add",CONTROL)
    git(repo,"-c","user.name=test","-c","user.email=test@example.invalid","commit","-m","control transition")
    return git(repo,"rev-parse","HEAD")

def checked_prepare(repo,out):
    if control(repo)["paused"]:
        raise ValueError("PAUSED")
    return prepare(repo,out)

class Transactional(unittest.TestCase):
    def setUp(self):
        self.fx=Atomic("test_01_atomic")
        self.addCleanup(self.fx.doCleanups)
        self.fx.setUp()
        self.env=patch.dict(os.environ,CTX)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.payload=event(MESH)
        self.payload["workflow_run"].update(run_attempt=1,head_sha="c"*40)
        self.args=dict(event="workflow_run",payload=self.payload,repository=REPO,
                       branch_ref=MAIN,flags={},ctx=CTX)
    def controlled(self):
        f=self.fx
        c=set_control(f.a,False,True)
        publish(f.a,c)
        return f.clone("writer"),f.clone("admin"),c
    def candidate(self):
        f=self.fx
        out,_=f.make(f.a,1)
        m=json.loads((out/"cas-manifest.json").read_text())
        wake=identity("workflow_run",self.payload,REPO,MAIN,{},CTX)
        trace=build(wake,bundle(f.a/DIR),bundle(out,True),m,f.parent,CTX)
        return out,m,trace
    def recovered(self,trace,m,args=None):
        return recover(self.fx.remote,REF,trace,m,**(args or self.args))
    def test_pause_wins_after_prepare(self):
        w,a,parent=self.controlled()
        out,_=self.fx.make(w,1)
        wc=checked_prepare(w,out)
        ac=set_control(a,True)
        publish(a,ac)
        with self.assertRaises(subprocess.CalledProcessError):publish(w,wc)
        self.assertEqual(self.fx.head(),ac)
        self.assertEqual(git(self.fx.remote,"show",ac+":"+DIR+"state.json"),
                         git(self.fx.remote,"show",parent+":"+DIR+"state.json"))
    def test_resume_does_not_resurrect_old_candidate(self):
        w,a,_=self.controlled()
        out,_=self.fx.make(w,1)
        wc=checked_prepare(w,out)
        publish(a,set_control(a,True))
        publish(a,set_control(a,False))
        with self.assertRaises(subprocess.CalledProcessError):publish(w,wc)
        self.assertEqual(control(a)["epoch"],2)
    def test_pause_blocks_new_validation(self):
        w,a,_=self.controlled()
        publish(a,set_control(a,True))
        p=self.fx.clone("paused")
        out,_=self.fx.make(p,1)
        with self.assertRaisesRegex(ValueError,"PAUSED"):checked_prepare(p,out)
    def test_concurrent_pause_and_publish(self):
        w,a,parent=self.controlled()
        out,_=self.fx.make(w,1)
        wc=checked_prepare(w,out)
        ac=set_control(a,True)
        ps=[subprocess.Popen(["git","-C",str(r),"push","origin",c+":"+REF],
                             stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            for r,c in ((w,wc),(a,ac))]
        for p in ps:p.communicate(timeout=20)
        self.assertEqual(sum(p.returncode==0 for p in ps),1)
        head=self.fx.head()
        self.assertIn(head,(wc,ac))
        self.assertEqual(git(self.fx.remote,"rev-list","--parents","-n","1",head).split(),[head,parent])
        if head==wc:
            # Administrator recomputes against the new committed memory.
            retry=self.fx.clone("pause_retry")
            publish(retry,set_control(retry,True))
            self.assertEqual(git(self.fx.remote,"show",self.fx.head()+":"+DIR+"state.json"),
                             git(self.fx.remote,"show",wc+":"+DIR+"state.json"))
        self.assertTrue(json.loads(git(self.fx.remote,"show",self.fx.head()+":"+CONTROL))["paused"])
    def test_crash_after_push_and_recover(self):
        out,m,t=self.candidate()
        code=("import os,sys; from pathlib import Path; "
              "from tools.beacon_atomic_cas import prepare,publish; "
              "p=Path(sys.argv[1]); publish(p,prepare(p,Path(sys.argv[2]))); os._exit(23)")
        proc=subprocess.run([sys.executable,"-c",code,str(self.fx.a),str(out)],check=False)
        self.assertEqual(proc.returncode,23)
        head=self.fx.head()
        self.assertNotEqual(head,self.fx.parent)
        self.assertFalse((out/"causal-persist.json").exists())
        before=git(self.fx.remote,"show-ref")
        r=self.recovered(t,m)
        self.assertEqual(r["proof"]["published_commit"],head)
        self.assertEqual(r["proof"]["new_uuids"],t["new_uuids"])
        self.assertEqual(r,self.recovered(t,m))
        self.assertEqual(git(self.fx.remote,"show-ref"),before)
        self.assertEqual(r["external_attestation"],False)
        print("R27B6_CRASH_AFTER_PUSH_RECOVERED",head,flush=True)
    def test_no_publish_not_recovered(self):
        _,m,t=self.candidate()
        with self.assertRaisesRegex(ValueError,"PUBLISH_NOT_FOUND"):self.recovered(t,m)
    def test_false_parent_run(self):
        out,m,t=self.candidate()
        publish(self.fx.a,prepare(self.fx.a,out))
        fake=copy.deepcopy(t)
        fake.pop("sha256")
        fake["wake"]["parent_run"]["id"]+=1
        with self.assertRaisesRegex(ValueError,"FALSE_PROVENANCE"):self.recovered(seal(fake),m)
    def test_forged_uuid_with_resealed_trace(self):
        out,m,t=self.candidate()
        publish(self.fx.a,prepare(self.fx.a,out))
        fake=copy.deepcopy(t)
        fake.pop("sha256")
        fake["new_uuids"]=["00000000-0000-0000-0000-000000000999"]
        with self.assertRaisesRegex(ValueError,"TRACE_MISMATCH"):self.recovered(seal(fake),m)
    def test_manifest_tamper(self):
        out,m,t=self.candidate()
        publish(self.fx.a,prepare(self.fx.a,out))
        m["after"]["state.json"]="0"*64
        with self.assertRaisesRegex(ValueError,"BUNDLE_HASH"):self.recovered(t,m)
    def test_wrong_run_context(self):
        out,m,t=self.candidate()
        publish(self.fx.a,prepare(self.fx.a,out))
        args=dict(self.args,ctx=dict(CTX,GITHUB_RUN_ATTEMPT="2"))
        with self.assertRaisesRegex(ValueError,"FALSE_PROVENANCE"):self.recovered(t,m,args)
