"""R2.7A local bare-remote integration exam; no GitHub credentials or network."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from tools.beacon_atomic_cas import DIR, FILES, REF, git, manifest, prepare, publish
from tools.beacon_external_receiver import process, seal
from tools.beacon_sensory_feedback import initial, advance
from test_beacon_external_receiver import fixture
from test_beacon_sensory_feedback import base, receiver, row

def write(root, values, artifact=False):
    for (k,v),data in zip(FILES.items(),values):
        p=root/(v if artifact else k)
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(data,sort_keys=True)+"\n")

def empty():
    s,r=process([],[],receiver({}))
    f,fr=advance(initial(base()),s,100020)
    return s,r,f,fr

def next_bundle(old, path, suffix):
    x=fixture()
    x["run_id"]=f"00000000-0000-0000-0000-{suffix:012d}"
    path.mkdir(parents=True,exist_ok=True)
    p=path/(x["run_id"]+".json")
    p.write_text(json.dumps(x))
    s,r=process(list(path.glob("*.json")),[],old[0])
    f,fr=advance(old[2],s,1800000000)
    return s,r,f,fr

class Atomic(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.remote=self.root/"remote.git"
        subprocess.run(["git","init","--bare",str(self.remote)],check=True,capture_output=True)
        self.a=self.root/"a"
        subprocess.run(["git","init","-b",REF.split("/")[-1],str(self.a)],check=True,capture_output=True)
        git(self.a,"config","user.name","test")
        git(self.a,"config","user.email","test@example.invalid")
        self.old=empty()
        write(self.a/DIR,self.old)
        git(self.a,"add",".")
        git(self.a,"commit","-m","genesis")
        git(self.a,"remote","add","origin",str(self.remote))
        git(self.a,"push","origin","HEAD:"+REF)
        self.parent=git(self.a,"rev-parse","HEAD")
        self.b=self.clone("b")
    def clone(self,name):
        p=self.root/name
        subprocess.run(["git","clone","-b",REF.split("/")[-1],str(self.remote),str(p)],check=True,capture_output=True)
        return p
    def make(self,repo,suffix,old=None,path=None):
        out=self.root/("out"+str(suffix))
        vals=next_bundle(old or self.old,path or self.root/("mail"+str(suffix)),suffix)
        write(out,vals,True)
        manifest(repo,out)
        return out,vals
    def head(self):
        return git(self.remote,"rev-parse",REF)
    def test_01_atomic(self):
        out,vals=self.make(self.a,1)
        c=prepare(self.a,out);publish(self.a,c)
        self.assertEqual(self.head(),c)
        self.assertEqual(git(self.remote,"rev-list","--parents","-n","1",c).split(),[c,self.parent])
        for k,v in zip(FILES,vals):
            self.assertEqual(json.loads(git(self.remote,"show",c+":"+DIR+k)),v)
    def test_02_conflict_between_jobs(self):
        a,_=self.make(self.a,1);b,_=self.make(self.b,2)
        c=prepare(self.b,b);publish(self.b,c)
        with self.assertRaisesRegex(ValueError,"CAS_CONFLICT"):prepare(self.a,a)
        self.assertEqual(self.head(),c)
    def test_03_conflict_after_check(self):
        a,_=self.make(self.a,1);b,_=self.make(self.b,2)
        ca=prepare(self.a,a);cb=prepare(self.b,b)
        publish(self.b,cb)
        with self.assertRaises(subprocess.CalledProcessError):publish(self.a,ca)
        self.assertEqual(self.head(),cb)
    def test_04_two_real_writers(self):
        a,_=self.make(self.a,1);b,_=self.make(self.b,2)
        ca=prepare(self.a,a);cb=prepare(self.b,b)
        ps=[subprocess.Popen(["git","-C",str(repo),"push","origin",c+":"+REF],stdout=subprocess.PIPE,stderr=subprocess.PIPE) for repo,c in [(self.a,ca),(self.b,cb)]]
        for p in ps:p.communicate(timeout=20)
        self.assertEqual(sum(p.returncode==0 for p in ps),1)
        self.assertEqual(self.head(),ca if ps[0].returncode==0 else cb)
    def test_05_repeat_uuid(self):
        out,v=self.make(self.a,1)
        publish(self.a,prepare(self.a,out))
        s,r=process(list((self.root/"mail1").glob("*.json")),[],v[0])
        f,fr=advance(v[2],s,1800000000)
        self.assertEqual(s,v[0]);self.assertEqual(f,v[2])
        self.assertEqual(r["new"],0);self.assertEqual(fr["new_distinct_completions_learned"],0)
    def test_06_repeat_completion(self):
        keys=[f"00000000-0000-0000-0000-{i:012d}" for i in (1,2)]
        s,r=advance(initial(base()),receiver({k:row(k,103000+i*3600,102000+i*3600,102800) for i,k in enumerate(keys)}),111000)
        self.assertEqual(r["new_distinct_completions_learned"],1)
    def test_07_historical_tamper(self):
        out,v=self.make(self.a,1)
        publish(self.a,prepare(self.a,out))
        p=next((self.root/"mail1").glob("*.json"))
        p.write_text(p.read_text()+" ")
        s,r=process([p],[],v[0])
        self.assertEqual(s,v[0]);self.assertEqual(r["rejected"][0]["reason"],"IMMUTABLE_CONFLICT")
        bad=self.root/"bad";write(bad,(s,r,v[2],v[3]),True)
        with self.assertRaisesRegex(ValueError,"RECEIVER_REFUSAL"):manifest(self.a,bad)
    def test_08_each_file_tamper(self):
        out,_=self.make(self.a,1)
        for name in FILES.values():
            p=out/name;raw=p.read_bytes();p.write_bytes(raw+b" ")
            with self.assertRaisesRegex(ValueError,"BUNDLE_HASH"):prepare(self.a,out)
            p.write_bytes(raw)
        self.assertEqual(self.head(),self.parent)
    def test_09_mixed_roots(self):
        out,v=self.make(self.a,1)
        p=out/"feedback/report.json";z=json.loads(p.read_text());z["receiver_state_sha256"]="0"*64;p.write_text(json.dumps(z))
        with self.assertRaisesRegex(ValueError,"ROOT_BINDING"):manifest(self.a,out)
    def test_10_abort_before_push(self):
        out,_=self.make(self.a,1)
        # The actual transaction worker prepares its commit and dies before publish.
        import sys
        code=("import os,sys; from pathlib import Path; "
              "from tools.beacon_atomic_cas import prepare; "
              "prepare(Path(sys.argv[1]),Path(sys.argv[2])); os._exit(17)")
        p=subprocess.run([sys.executable,"-c",code,str(self.a),str(out)],check=False)
        self.assertEqual(p.returncode,17)
        self.assertNotEqual(git(self.a,"rev-parse","HEAD"),self.parent)
        self.assertEqual(self.head(),self.parent)
        self.assertEqual(git(self.remote,"show",self.parent+":"+DIR+"state.json"),
                         git(self.remote,"show",self.head()+":"+DIR+"state.json"))
    def test_11_recompute(self):
        a,winner=self.make(self.a,1)
        b,loser=self.make(self.b,2)
        winner_id=next(iter(winner[0]["records"]))
        loser_id=next(iter(loser[0]["records"]))
        self.assertNotEqual(winner_id,loser_id)
        losing_file=self.root/"mail2"/(loser_id+".json")
        losing_bytes=losing_file.read_bytes()
        ca=prepare(self.a,a)
        cb=prepare(self.b,b)
        publish(self.a,ca)
        with self.assertRaises(subprocess.CalledProcessError):
            publish(self.b,cb)
        self.assertEqual(self.head(),ca)
        c=self.clone("c")
        prior=tuple(json.loads((c/DIR/k).read_text()) for k in FILES)
        self.assertEqual(prior,winner)
        # Recompute from the actual winning commit and exactly the original packets.
        mail=self.root/"retry-mail"
        mail.mkdir()
        (mail/(winner_id+".json")).write_bytes((self.root/"mail1"/(winner_id+".json")).read_bytes())
        (mail/(loser_id+".json")).write_bytes(losing_bytes)
        s,r=process(list(mail.glob("*.json")),[],prior[0])
        f,fr=advance(prior[2],s,1800000000)
        self.assertEqual(set(s["records"]),{winner_id,loser_id})
        self.assertEqual(s["records"][winner_id],winner[0]["records"][winner_id])
        self.assertEqual(s["records"][loser_id],loser[0]["records"][loser_id])
        self.assertEqual(r["new"],1)
        self.assertEqual(fr["new_packets"],1)
        self.assertEqual(f["seen"],{k:v["mailbox_sha256"] for k,v in s["records"].items()})
        out=self.root/"retry-out"
        write(out,(s,r,f,fr),True)
        m=manifest(c,out)
        self.assertEqual(m["parent"],ca)
        cc=prepare(c,out)
        publish(c,cc)
        self.assertEqual(self.head(),cc)
        self.assertEqual(git(self.remote,"rev-list","--parents","-n","1",cc).split(),[cc,ca])
        for k,v in zip(FILES,(s,r,f,fr)):
            self.assertEqual(json.loads(git(self.remote,"show",cc+":"+DIR+k)),v)
        # Identical replay cannot insert either UUID or learn it again.
        s2,r2=process(list(mail.glob("*.json")),[],s)
        f2,fr2=advance(f,s2,1800000000)
        self.assertEqual(s2,s)
        self.assertEqual(f2,f)
        self.assertEqual(r2["new"],0)
        self.assertEqual(fr2["new_packets"],0)
        self.assertEqual(fr2["new_distinct_completions_learned"],0)
        self.assertEqual(fr2["new_prospective_scores"],0)
        self.assertEqual((mail/(loser_id+".json")).read_bytes(),losing_bytes)
        print("R27A_EXACT_LOSER_RECOVERY_PASS",loser_id,flush=True)
    def test_12_authority(self):
        out,v=self.make(self.a,1)
        p=out/"report.json";z=json.loads(p.read_text());z["dispatch_authorized"]=True;p.write_text(json.dumps(z))
        with self.assertRaisesRegex(ValueError,"AUTHORITY"):manifest(self.a,out)
        self.assertEqual(self.head(),self.parent)
