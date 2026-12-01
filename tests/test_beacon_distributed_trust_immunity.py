import base64
import copy
import subprocess
import tempfile
import unittest
from pathlib import Path
from tools.beacon_distributed_trust_immunity import (
    initial,transition,replay,checkpoint,affected,policy,EVENT,CHECKPOINT
)
from tools.beacon_native_provenance_verifier import canonical,sha

class DistributedTrust(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.dir=Path(t.name)
        self.p={"schema":"janus.beacon.distributed.policy.v1","graph":{},"governors":{},"anchors":{}}
        for role,prefix in (("governors","g"),("anchors","a")):
            for i in range(4):
                k=prefix+str(i);self.p[role][k]=self.key(k)
                self.p["graph"][k]=["root-"+k];self.p["graph"]["root-"+k]=[]
        self.pin=sha(canonical(self.p));self.s=initial(self.p,self.pin,"test")
    def key(self,k):
        pem=self.dir/(k+".pem")
        subprocess.run(["openssl","genpkey","-algorithm","ED25519","-out",str(pem)],check=True,capture_output=True)
        raw=subprocess.check_output(["openssl","pkey","-in",str(pem),"-pubout","-outform","DER"])[-32:]
        return {"operator":k,"node":k,"public_key_b64":base64.b64encode(raw).decode(),"not_before":0,"not_after":1000,"revoked":False}
    def sign(self,k,prefix,p):
        with tempfile.NamedTemporaryFile(dir=self.dir) as f:
            f.write(prefix+canonical(p));f.flush()
            sig=subprocess.check_output(["openssl","pkeyutl","-sign","-inkey",str(self.dir/(k+".pem")),"-rawin","-in",f.name])
        return base64.b64encode(sig).decode()
    def event(self,kind,body,old=("g0","g1","g2"),new=(),at=10):
        p={"schema":"janus.beacon.distributed.event.v1","ledger":"test","sequence":self.s["sequence"]+1,"parent":self.s["head"],"policy_sha256":sha(canonical(self.s["policy"])),"at":at,"kind":kind,"body":body}
        return {"payload":p,"old_signatures":{k:self.sign(k,EVENT,p) for k in old},"new_signatures":{k:self.sign(k,EVENT,p) for k in new}}
    def fact(self,k,deps=()):
        e=self.event("REGISTER_FACT",{"fact_id":k,"evidence_sha256":"f"*64,"depends_on":list(deps)})
        self.s=transition(self.s,e);return e
    def rotated(self):
        p=copy.deepcopy(self.p);p["governors"]={}
        for i in range(4):
            k="n"+str(i);p["governors"][k]=self.key(k);p["graph"][k]=["root-"+k];p["graph"]["root-"+k]=[]
        return p
    def cert(self,signers=("a0","a1","a2"),at=20):
        p={"schema":"janus.beacon.distributed.checkpoint.v1","ledger":"test","sequence":self.s["sequence"],"head":self.s["head"],"policy_sha256":sha(canonical(self.s["policy"])),"nonce":"1"*64,"observed_at":at}
        return {"payload":p,"signatures":{k:self.sign(k,CHECKPOINT,p) for k in signers}}
    def check(self,c,now=25):
        return checkpoint(self.s,c,sha(canonical(c)),"1"*64,now)
    def test_quorum_one_fault_model(self):
        body={"fact_id":"x","evidence_sha256":"f"*64,"depends_on":[]}
        with self.assertRaisesRegex(ValueError,"QUORUM"):transition(self.s,self.event("REGISTER_FACT",body,old=("g0","g1")))
        self.fact("x");self.assertEqual(self.s["sequence"],1)
    def test_common_dependency_rejected(self):
        self.p["graph"]["root-a0"]=["root-g0"]
        with self.assertRaisesRegex(ValueError,"SHARED_DOMAIN"):policy(self.p)
    def test_key_and_operator_alias(self):
        for field in ("public_key_b64","operator"):
            p=copy.deepcopy(self.p);p["anchors"]["a0"][field]=p["governors"]["g0"][field]
            with self.assertRaisesRegex(ValueError,"ALIAS"):policy(p)
    def test_joint_rotation_and_old_key_rejected(self):
        p=self.rotated()
        with self.assertRaisesRegex(ValueError,"QUORUM"):transition(self.s,self.event("ROTATE",{"policy":p}))
        self.s=transition(self.s,self.event("ROTATE",{"policy":p},new=("n0","n1","n2")))
        with self.assertRaisesRegex(ValueError,"UNKNOWN_SIGNER"):self.fact("x")
        e=self.event("REGISTER_FACT",{"fact_id":"x","evidence_sha256":"f"*64,"depends_on":[]},old=("n0","n1","n2"))
        self.s=transition(self.s,e);self.assertEqual(self.s["sequence"],2)
    def test_rotation_cannot_reuse_retired_key(self):
        p=self.rotated();self.s=transition(self.s,self.event("ROTATE",{"policy":p},new=("n0","n1","n2")))
        q=copy.deepcopy(p);q["governors"]=copy.deepcopy(self.p["governors"])
        with self.assertRaisesRegex(ValueError,"KEY_ID_REUSE"):transition(self.s,self.event("ROTATE",{"policy":q},old=("n0","n1","n2"),new=("g0","g1","g2")))
    def test_anchor_policy_immutable(self):
        p=self.rotated();p["anchors"]["a0"]["not_after"]=999
        with self.assertRaisesRegex(ValueError,"ANCHOR_CHANGE"):transition(self.s,self.event("ROTATE",{"policy":p},new=("n0","n1","n2")))
    def test_transitive_revocation_preserves_facts(self):
        self.fact("a");self.fact("b",("a",));self.fact("c",("b",));self.fact("d")
        before=copy.deepcopy(self.s["facts"])
        self.s=transition(self.s,self.event("REVOKE_FACT",{"fact_id":"a","reason_sha256":"e"*64}))
        self.assertEqual(affected(self.s),["a","b","c"]);self.assertEqual(self.s["facts"],before)
        with self.assertRaisesRegex(ValueError,"REVOKED_DEPENDENCY"):self.fact("e",("c",))
    def test_checkpoint_rollback_and_pin(self):
        old=copy.deepcopy(self.s);self.fact("a");c=self.cert()
        with self.assertRaisesRegex(ValueError,"CHECKPOINT_MISMATCH"):checkpoint(old,c,sha(canonical(c)),"1"*64,25)
        with self.assertRaisesRegex(ValueError,"PIN_MISMATCH"):checkpoint(self.s,c,"0"*64,"1"*64,25)
        self.assertEqual(self.check(c)["decision"],"STRUCTURAL_CHECKPOINT_CANDIDATE")
    def test_checkpoint_stale_and_nonce(self):
        c=self.cert()
        with self.assertRaisesRegex(ValueError,"CHECKPOINT_TIME"):self.check(c,321)
        with self.assertRaisesRegex(ValueError,"CHECKPOINT_BINDING"):checkpoint(self.s,c,sha(canonical(c)),"2"*64,25)
    def test_governors_not_anchor_quorum(self):
        with self.assertRaisesRegex(ValueError,"UNKNOWN_SIGNER"):self.check(self.cert(("g0","g1","g2")))
    def test_tampered_signature(self):
        e=self.event("REGISTER_FACT",{"fact_id":"x","evidence_sha256":"f"*64,"depends_on":[]});e["payload"]["body"]["evidence_sha256"]="e"*64
        with self.assertRaisesRegex(ValueError,"SIGNATURE"):transition(self.s,e)
    def test_replay_no_authority(self):
        e=self.fact("x");self.assertEqual(replay(self.p,self.pin,"test",[e]),self.s)
        q=self.check(self.cert())
        self.assertFalse(q["authority"]);self.assertFalse(q["learning_authorized"]);self.assertIsNone(q["external_ratification"])
        print("R28G4_DISTRIBUTED_STRUCTURAL_IMMUNITY_PASS",flush=True)

    def test_quorum_subset_same_logical_head(self):
        body={"fact_id":"x","evidence_sha256":"f"*64,"depends_on":[]}
        a=self.event("REGISTER_FACT",body,old=("g0","g1","g2"))
        b=self.event("REGISTER_FACT",body,old=("g0","g1","g3"))
        self.assertEqual(transition(self.s,a),transition(self.s,b))
