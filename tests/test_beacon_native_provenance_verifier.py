import base64
import copy
import subprocess
import tempfile
import unittest
from pathlib import Path
from tools.beacon_native_provenance_verifier import evaluate,canonical,sha,PREFIX,load

def b64(x):return base64.b64encode(x).decode()

class NativeProvenance(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.p=Path(t.name)
        self.r={"schema":"janus.beacon.anchor.registry.v1","graph":{"a":["root-a"],"b":["root-b"],"root-a":[],"root-b":[]},"keys":{},"used_nonces":[]}
        for k in ("a","b"):
            pem=self.p/(k+".pem")
            subprocess.run(["openssl","genpkey","-algorithm","ED25519","-out",str(pem)],check=True,capture_output=True)
            der=subprocess.check_output(["openssl","pkey","-in",str(pem),"-pubout","-outform","DER"])
            self.r["keys"][k]={"operator":k,"node":k,"public_key_b64":b64(der[-32:]),"not_before":10,"not_after":500,"revoked":False}
        self.c={"schema":"janus.beacon.anchor.challenge.v1","nonce":"1"*64,"issued_at":100,"expires_at":200,"input_sha256":"2"*64,"code_sha256":"3"*64,"kind":"DETERMINISTIC_CANARY_REPRODUCTION"}
    def pins(self):return sha(canonical(self.r)),sha(canonical(self.c))
    def receipt(self,k="a",output=b"result",at=120):
        rh,ch=self.pins()
        p={"schema":"janus.beacon.anchor.receipt.v1","registry_sha256":rh,"challenge_sha256":ch,"key_id":k,"observed_at":at,"output_sha256":sha(output)}
        m=self.p/"msg";m.write_bytes(PREFIX+canonical(p))
        sig=subprocess.check_output(["openssl","pkeyutl","-sign","-inkey",str(self.p/(k+".pem")),"-rawin","-in",str(m)])
        return {"payload":p,"signature_b64":b64(sig),"output_b64":b64(output)}
    def run_exam(self,rows):
        rh,ch=self.pins();return evaluate(self.r,rh,self.c,ch,rows,150)
    def test_real_signatures_only_candidate(self):
        q=self.run_exam([self.receipt(),self.receipt("b")])
        self.assertEqual(q["decision"],"STRUCTURAL_RECOVERY_CANDIDATE")
        self.assertIsNone(q["source_independence_attested"]);self.assertFalse(q["authority"]);self.assertFalse(q["conflict_release"])
    def test_tamper_signature(self):
        e=self.receipt();e["signature_b64"]=b64(bytes(64))
        self.assertEqual(self.run_exam([e])["rejected"][0]["reason"],"SIGNATURE")
    def test_tamper_payload_and_output(self):
        e=self.receipt();e["payload"]["observed_at"]=121
        self.assertEqual(self.run_exam([e])["rejected"][0]["reason"],"SIGNATURE")
        e=self.receipt();e["output_b64"]=b64(b"changed")
        self.assertEqual(self.run_exam([e])["rejected"][0]["reason"],"OUTPUT_BINDING")
    def test_shared_transitive_root(self):
        self.r["graph"]["root-b"]=["root-a"]
        self.assertEqual(self.run_exam([self.receipt(),self.receipt("b")])["decision"],"INDEPENDENCE_HOLD")
    def test_duplicates_not_quorum(self):
        e=self.receipt();q=self.run_exam([e]*20)
        self.assertEqual(q["distinct_keys"],["a"]);self.assertEqual(q["decision"],"INDEPENDENCE_HOLD")
    def test_same_operator(self):
        self.r["keys"]["b"]["operator"]="a"
        self.assertEqual(self.run_exam([self.receipt(),self.receipt("b")])["decision"],"INDEPENDENCE_HOLD")
    def test_conflicting_signed_outputs(self):
        q=self.run_exam([self.receipt(),self.receipt("b",b"wrong")])
        self.assertEqual(q["decision"],"CONFLICT_HOLD");self.assertFalse(q["conflict_release"])
    def test_revoked_expired_and_future(self):
        self.r["keys"]["a"]["revoked"]=True
        self.assertEqual(self.run_exam([self.receipt()])["rejected"][0]["reason"],"KEY_LIFECYCLE")
        self.r["keys"]["a"]["revoked"]=False;self.r["keys"]["a"]["not_after"]=140
        self.assertEqual(self.run_exam([self.receipt()])["rejected"][0]["reason"],"KEY_LIFECYCLE")
        self.r["keys"]["a"]["not_after"]=500
        self.assertEqual(self.run_exam([self.receipt(at=160)])["rejected"][0]["reason"],"KEY_LIFECYCLE")
    def test_pins_and_challenge_binding(self):
        e=self.receipt();rh,ch=self.pins()
        with self.assertRaisesRegex(ValueError,"PIN_MISMATCH"):evaluate(self.r,"0"*64,self.c,ch,[e],150)
        self.c["nonce"]="4"*64
        self.assertEqual(self.run_exam([e])["rejected"][0]["reason"],"RECEIPT_BINDING")
    def test_replay_ledger_and_time(self):
        self.r["used_nonces"].append(self.c["nonce"])
        with self.assertRaisesRegex(ValueError,"REPLAY_NONCE"):self.run_exam([])
        self.r["used_nonces"]=[]
        rh,ch=self.pins()
        with self.assertRaisesRegex(ValueError,"CHALLENGE_TIME"):evaluate(self.r,rh,self.c,ch,[],201)
    def test_unknown_and_cyclic_graph(self):
        self.r["graph"]["a"]=["missing"]
        with self.assertRaisesRegex(ValueError,"PROVENANCE_GRAPH"):self.run_exam([])
        self.r["graph"]["a"]=["b"];self.r["graph"]["b"]=["a"]
        with self.assertRaisesRegex(ValueError,"PROVENANCE_GRAPH"):self.run_exam([])
    def test_duplicate_json_rejected(self):
        p=self.p/"duplicate.json";p.write_text('{"x":1,"x":2}')
        with self.assertRaisesRegex(ValueError,"DUPLICATE_JSON_KEY"):load(p)
    def test_read_only_deterministic(self):
        e=[self.receipt(),self.receipt("b")];before=copy.deepcopy((self.r,self.c,e))
        self.assertEqual(self.run_exam(e),self.run_exam(e));self.assertEqual((self.r,self.c,e),before)
        print("R28G2_NATIVE_ED25519_RULES_PASS",flush=True)
