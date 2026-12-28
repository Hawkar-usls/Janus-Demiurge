import unittest
from tools.conductor_demi_head_auth_r1 import sign, verify, SCHEMA
SHA="a"*40
SOURCE="b"*64
KEY=b"k"*32
PATH=".github/workflows/janus-demiurge-conductor.yml"
ALLOW={"conductor":{"workflow_path":PATH,"source_sha256":SOURCE}}
def packet():
    body={"schema":SCHEMA,"issuer":"DEMI-HEAD","signal_id":"s-1",
          "mechanism_id":"conductor","workflow_path":PATH,
          "target_commit_sha":SHA,"source_sha256":SOURCE}
    return dict(body,signature=sign(body,KEY))
def check(p,**kwargs):
    return verify(p,KEY,trusted_main_sha=SHA,allowlist=ALLOW,**kwargs)["status"]
class AuthTests(unittest.TestCase):
    def test_authenticated_but_not_executed(self):
        result=verify(packet(),KEY,trusted_main_sha=SHA,allowlist=ALLOW,consumed_signal_ids=set())
        self.assertEqual(result["status"],"AUTHENTICATED_PREFLIGHT_ONLY")
        self.assertFalse(result["execution_authorized"])
    def test_missing_ledger_holds(self):
        self.assertEqual(check(packet()),"HOLD_DURABLE_REPLAY_LEDGER_UNAVAILABLE")
    def test_replay_rejected(self):
        self.assertEqual(check(packet(),consumed_signal_ids={"s-1"}),"REPLAY_REJECTED")
    def test_spoofed_issuer_rejected(self):
        p=packet();p["issuer"]="DEMI-HEAD";p["source_sha256"]="c"*64
        self.assertEqual(check(p,consumed_signal_ids=set()),"INVALID_SIGNATURE")
    def test_stale_sha_rejected(self):
        self.assertEqual(verify(packet(),KEY,trusted_main_sha="f"*40,allowlist=ALLOW,consumed_signal_ids=set())["status"],"STALE_MAIN_SHA")
    def test_wrong_workflow_rejected(self):
        p=packet();p["workflow_path"]=".github/workflows/other.yml"
        p["signature"]=sign({k:v for k,v in p.items() if k!="signature"},KEY)
        self.assertEqual(check(p,consumed_signal_ids=set()),"WORKFLOW_OR_SOURCE_PIN_MISMATCH")
if __name__=="__main__":
    unittest.main()
