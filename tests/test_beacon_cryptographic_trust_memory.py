import base64
import copy
import sqlite3
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tools.beacon_cryptographic_trust_memory import append,inspect,report,root,PREFIX
from tools.beacon_native_provenance_verifier import canonical,sha,PREFIX as RECEIPT_PREFIX

def b64(x):return base64.b64encode(x).decode()

class TrustMemory(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.p=Path(t.name);self.db=self.p/"ledger.db"
        self.keys={}
        for k in ("gov","a","b","c"):
            pem=self.p/(k+".pem")
            subprocess.run(["openssl","genpkey","-algorithm","ED25519","-out",str(pem)],check=True,capture_output=True)
            self.keys[k]=b64(subprocess.check_output(["openssl","pkey","-in",str(pem),"-pubout","-outform","DER"])[-32:])
        self.auth=self.keys["gov"];self.id="test-ledger"
        self.s={"head":root(self.auth,self.id),"sequence":0}
        self.r={"schema":"janus.beacon.anchor.registry.v1","graph":{"a":["root-a"],"b":["root-b"],"root-a":[],"root-b":[]},"keys":{k:self.key(k) for k in ("a","b")},"used_nonces":[]}
        self.add("GENESIS",{"registry":self.r},10)
    def key(self,k,start=10):
        return {"operator":k,"node":k,"public_key_b64":self.keys[k],"not_before":start,"not_after":500,"revoked":False}
    def sign(self,k,prefix,p):
        with tempfile.NamedTemporaryFile(dir=self.p) as f:
            f.write(prefix+canonical(p));f.flush()
            return b64(subprocess.check_output(["openssl","pkeyutl","-sign","-inkey",str(self.p/(k+".pem")),"-rawin","-in",f.name]))
    def event(self,kind,body,at):
        p={"schema":"janus.beacon.trust.event.v1","ledger_id":self.id,"sequence":self.s["sequence"]+1,"parent":self.s["head"],"at":at,"kind":kind,"body":body}
        return {"payload":p,"signature_b64":self.sign("gov",PREFIX,p)}
    def add(self,kind,body,at):
        self.s=append(self.db,self.auth,self.id,self.s["head"],self.event(kind,body,at))
        return self.s
    def batch(self,nonce="1"*64,conflict=False):
        c={"schema":"janus.beacon.anchor.challenge.v1","nonce":nonce,"issued_at":100,"expires_at":200,"input_sha256":"2"*64,"code_sha256":"3"*64,"kind":"DETERMINISTIC_CANARY_REPRODUCTION"}
        rows=[]
        for k in ("a","b"):
            output=b"different" if conflict and k=="b" else b"result"
            p={"schema":"janus.beacon.anchor.receipt.v1","registry_sha256":sha(canonical(self.s["registry"])),"challenge_sha256":sha(canonical(c)),"key_id":k,"observed_at":120,"output_sha256":sha(output)}
            rows.append({"payload":p,"signature_b64":self.sign(k,RECEIPT_PREFIX,p),"output_b64":b64(output)})
        return {"challenge":c,"receipts":rows}
    def test_persistence_and_reopen(self):
        self.add("RECORD_BATCH",self.batch(),150)
        s=inspect(self.db,self.auth,self.id,self.s["head"])
        self.assertEqual(s,self.s);self.assertEqual(report(s)["consumed_nonces"],1)
    def test_nonce_replay_after_restart(self):
        self.add("RECORD_BATCH",self.batch(),150)
        self.s=inspect(self.db,self.auth,self.id,self.s["head"])
        with self.assertRaisesRegex(ValueError,"REPLAY_NONCE"):self.add("RECORD_BATCH",self.batch(),151)
        self.assertEqual(inspect(self.db,self.auth,self.id,self.s["head"]),self.s)
    def test_revocation_retains_history(self):
        self.add("RECORD_BATCH",self.batch(),150)
        previous=copy.deepcopy(self.s["batches"])
        self.add("REVOKE",{"key_id":"a","reason_sha256":"a"*64},151)
        self.assertEqual(self.s["batches"],previous)
        self.assertEqual(report(self.s)["historical_batches_affected_by_revocation"],["1"*64])
        with self.assertRaisesRegex(ValueError,"INVALID_BATCH"):self.add("RECORD_BATCH",self.batch("4"*64),152)
    def test_registration_no_graph_rewrite(self):
        with self.assertRaisesRegex(ValueError,"GRAPH_REWRITE"):self.add("REGISTER",{"key_id":"c","key":self.key("c",20),"new_nodes":{"a":[],"c":[]}},20)
        self.add("REGISTER",{"key_id":"c","key":self.key("c",20),"new_nodes":{"c":["root-a"]}},20)
        self.assertEqual(len(self.s["registry"]["keys"]),3)
    def test_signed_conflict_resolution_note_never_releases(self):
        self.add("RECORD_BATCH",self.batch(conflict=True),150)
        n="1"*64;c=self.s["conflicts"][n]
        self.add("RESOLUTION_NOTE",{"nonce":n,"conflict_event":c["event"],"proposed_output_sha256":c["outputs"][0],"evidence_sha256":"e"*64},151)
        self.assertEqual(self.s["conflicts"][n]["status"],"HOLD")
        self.assertFalse(report(self.s)["conflict_release"])
    def test_invalid_signature_and_rollback(self):
        e=self.event("REVOKE",{"key_id":"a","reason_sha256":"a"*64},20);e["signature_b64"]=b64(bytes(64))
        with self.assertRaisesRegex(ValueError,"GOVERNANCE_SIGNATURE"):append(self.db,self.auth,self.id,self.s["head"],e)
        self.assertEqual(inspect(self.db,self.auth,self.id,self.s["head"]),self.s)
    def test_concurrent_cas_one_winner(self):
        events=[self.event("REVOKE",{"key_id":k,"reason_sha256":"a"*64},20) for k in ("a","b")]
        def worker(e):
            try:return append(self.db,self.auth,self.id,self.s["head"],e)["head"]
            except ValueError as ex:return str(ex)
        with ThreadPoolExecutor(max_workers=2) as ex:out=list(ex.map(worker,events))
        self.assertEqual(out.count("CAS_HEAD"),1)
        self.assertEqual(inspect(self.db,self.auth,self.id,next(x for x in out if x!="CAS_HEAD"))["sequence"],2)
    def test_checkpoint_detects_deleted_tail(self):
        self.add("REVOKE",{"key_id":"a","reason_sha256":"a"*64},20)
        with sqlite3.connect(self.db) as db:db.execute("DELETE FROM events WHERE seq=2")
        with self.assertRaisesRegex(ValueError,"CHECKPOINT_MISMATCH"):inspect(self.db,self.auth,self.id,self.s["head"])
    def test_tampered_row_rejected(self):
        with sqlite3.connect(self.db) as db:
            raw=db.execute("SELECT raw FROM events WHERE seq=1").fetchone()[0]
            db.execute("UPDATE events SET raw=? WHERE seq=1",(raw+b" ",))
        with self.assertRaisesRegex(ValueError,"NONCANONICAL_OR_SEQUENCE"):inspect(self.db,self.auth,self.id,self.s["head"])
    def test_time_rollback_and_wrong_ledger(self):
        with self.assertRaisesRegex(ValueError,"TIME_ROLLBACK"):self.add("REVOKE",{"key_id":"a","reason_sha256":"a"*64},9)
        e=self.event("REVOKE",{"key_id":"a","reason_sha256":"a"*64},20)
        e["payload"]["ledger_id"]="different"
        with self.assertRaisesRegex(ValueError,"LEDGER_BINDING"):append(self.db,self.auth,self.id,self.s["head"],e)
    def test_authority_never_granted(self):
        q=report(self.s)
        for k in ("authority","learning_authorized","production","conflict_release"):self.assertFalse(q[k])
        self.assertIsNone(q["external_registry_ratification"])
        print("R28G3_CRYPTOGRAPHIC_TRUST_MEMORY_PASS",flush=True)

    def test_revoked_key_cannot_return_under_new_id(self):
        self.add("REVOKE",{"key_id":"a","reason_sha256":"a"*64},20)
        alias=self.key("c",20);alias["public_key_b64"]=self.keys["a"]
        with self.assertRaisesRegex(ValueError,"KEY_ALIAS"):
            self.add("REGISTER",{"key_id":"c","key":alias,"new_nodes":{"c":["root-b"]}},20)
        self.assertEqual(inspect(self.db,self.auth,self.id,self.s["head"]),self.s)

    def test_rejected_batch_never_consumes_nonce(self):
        b=self.batch();b["receipts"][0]["signature_b64"]=b64(bytes(64))
        with self.assertRaisesRegex(ValueError,"INVALID_BATCH"):self.add("RECORD_BATCH",b,150)
        self.assertEqual(inspect(self.db,self.auth,self.id,self.s["head"])["registry"]["used_nonces"],[])
        self.add("RECORD_BATCH",self.batch(),150)
        self.assertEqual(report(self.s)["consumed_nonces"],1)
