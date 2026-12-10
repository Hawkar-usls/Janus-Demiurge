"""Central KEY external inference admission. No arbitrary URLs, no paid fallback.
Only migrated Cinema is live-capable after merge; other consumers stay HOLD
until their own central transport and free-account evidence are reviewed.
"""
import base64, hashlib, json, re, os, unittest
from tools.key_cat_log_daily import Hold, write_once, sha
from tools.key_smartkeyring import SmartKeyring
SCHEMA="janus.key.external_ai.request.v1"
ENGINEERING_ORGANS=("RUBICON","MONKEYPATCHER")
ENGINEERING_ROUTE="copilot-engineering-advisory"
ENGINEERING_FIELDS={"source_commit","target_sha256","defect_sha256","baseline_sha256","native_attempt_sha256"}
POLICY={
 **{organ: {"route":ENGINEERING_ROUTE,"status":"HOLD_BILLING_ROWAN_UNVERIFIED"} for organ in ENGINEERING_ORGANS},
 "CINEMA": {"route":"gemini-cinema-source-study","status":"MIGRATED_CANDIDATE","model":"gemini-3.1-flash-lite"},
 "GOLEM":{"route":"free-federation","status":"HOLD_MIGRATION_REQUIRED"},
 "GENESIS":{"route":"provider-fallback","status":"HOLD_MIGRATION_REQUIRED"},
 "INAIHR":{"route":"external-graph-synth","status":"HOLD_MIGRATION_REQUIRED"},
 "AURA":{"route":"external-research","status":"HOLD_MIGRATION_REQUIRED"},
 "CLAWDBOT":{"route":"external-model-bridge","status":"HOLD_MIGRATION_REQUIRED"},
}
def request(organ,route,task,payload):
    if organ not in POLICY or POLICY[organ]["route"]!=route:raise Hold("KEY_UNAPPROVED_ROUTE")
    if not isinstance(task,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}",task):raise Hold("KEY_TASK_ID")
    if organ in ENGINEERING_ORGANS:
        if not isinstance(payload,dict) or set(payload)!=ENGINEERING_FIELDS:
            raise Hold("KEY_ENGINEERING_EVIDENCE_FIELDS")
        for field,value in payload.items():
            if not isinstance(value,str) or not re.fullmatch(r"[a-f0-9]{40}" if field=="source_commit" else r"[a-f0-9]{64}",value):
                raise Hold("KEY_ENGINEERING_EVIDENCE_HASH")
    raw=json.dumps(payload,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if not 1<=len(raw)<=180000:raise Hold("KEY_PAYLOAD_BOUND")
    return {"schema":SCHEMA,"organ":organ,"route":route,"task":task,"payload_sha256":hashlib.sha256(raw).hexdigest(),"max_calls":1,"paid_budget":0,"no_retry":True,"training_admitted":False}
def prepare_engineering_advice(organ,task,evidence):
    """Plan-only request; hashes are identifiers, not proof of a passed exam.
    No provider credential, network transport, claim, execution or training.
    """
    if organ not in ENGINEERING_ORGANS:
        raise Hold("KEY_ENGINEERING_ORGAN")
    q=request(organ,ENGINEERING_ROUTE,task,evidence)
    return {"status":"HOLD_BILLING_ROWAN_UNVERIFIED","request":q,
            "provider":"github_copilot","provider_calls":0,
            "production_authority":False,"training_admitted":False}

def require_scope(env):
    if env.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or env.get("GITHUB_REF")!="refs/heads/main" or env.get("GITHUB_RUN_ATTEMPT")!="1" or not re.fullmatch(r"[0-9]+",env.get("GITHUB_RUN_ID","")):
        raise Hold("KEY_UNTRUSTED_RUNTIME")
def receipt(read,commit,name):
    if not re.fullmatch(r"[a-f0-9]{40}",commit or ""):raise Hold("KEY_RESERVATION_COMMIT")
    try:
        r=read("/contents/key-history/reservations/"+name+".json?ref="+commit)
        raw=base64.b64decode(r["content"].replace("\n",""),validate=True)
        if len(raw)>16000 or r["path"]!="key-history/reservations/"+name+".json" or hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=r["sha"]:raise Hold("KEY_RESERVATION_BLOB")
        return json.loads(raw)
    except (KeyError,ValueError,TypeError):raise Hold("KEY_RESERVATION_FORMAT") from None
def execute_cinema(*,row,sentences,rec,key,oauth,token,slot,name,read,generate,billing,env=None,claim=write_once):
    env=os.environ if env is None else env;require_scope(env)
    rid=env["GITHUB_RUN_ID"];ident=row["id"]
    if rec["run_id"]!=rid or rec["film_id"]!=ident or name!="cinema-gemini-e1-"+str(ident) or not re.fullmatch(r"cinema-gemini-day-[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]+",slot):raise Hold("KEY_TASK_BINDING")
    q=request("CINEMA","gemini-cinema-source-study",name,{"row":row,"sentences":sentences})
    daily=receipt(read,rec["daily_reservation"],slot);r=receipt(read,rec["reservation"],name)
    if daily!={"schema":"janus.rowan.cinema.daily.v1","utc_day":rec["utc_day"],"film_id":ident,"run_id":rid,"max_calls":1,"paid_budget":0}:raise Hold("KEY_DAILY_RESERVATION")
    if r!={"schema":"janus.rowan.reservation.v1","provider":"gemini","film_id":ident,"run_id":rid,"max_calls":1,"paid_budget":0,"no_retry":True,"free_gate":rec["free_gate"]}:raise Hold("KEY_ROWAN_RESERVATION")
    ring=SmartKeyring([("GEMINI_API_KEY","gemini",key)])
    credential=ring.get_best_key("gemini")
    proof=billing(credential.secret,oauth)
    if proof!=rec["free_gate"] or proof.get("billing_enabled") is not False or proof.get("account_linked") is not False:raise Hold("KEY_FREE_PROOF")
    # Atomic create-only claim; any failed or ambiguous write blocks POST.
    entry={**q,"schema":"janus.key.external_ai.claim.v1","run_id":rid,"reservation_commit":rec["reservation"],"daily_commit":rec["daily_reservation"],"billing_proof":proof}
    rec["key_egress_claim"]=claim("reservations","external-ai-"+name,entry,token)
    if not re.fullmatch(r"[a-f0-9]{40}",rec["key_egress_claim"]):raise Hold("KEY_CLAIM_UNVERIFIED")
    rec["key_request_sha256"]=sha(q);rec["provider_calls"]=1
    # One attempt. No retry even on ambiguous network failure.
    rec["keyring"]="SMARTKEYRING_R33"
    try:
        result=generate(credential.secret,row,sentences)
        ring.report_status(credential.alias,True)
        return result
    except Exception:
        ring.bury(credential.alias)
        raise
class Tests(unittest.TestCase):
    def test_engineering_plan_only(self):
        evidence={"source_commit":"a"*40,**{f:"b"*64 for f in ENGINEERING_FIELDS if f!="source_commit"}}
        for organ in ENGINEERING_ORGANS:
            r=prepare_engineering_advice(organ,"defect-1",evidence)
            self.assertEqual(r["status"],"HOLD_BILLING_ROWAN_UNVERIFIED")
            self.assertEqual(r["provider_calls"],0)
            self.assertFalse(r["production_authority"])
            self.assertFalse(r["training_admitted"])
            self.assertEqual(r["request"]["paid_budget"],0)
            self.assertTrue(r["request"]["no_retry"])
            with self.assertRaises(Hold):
                prepare_engineering_advice(organ,"defect-1",dict(evidence,prompt="arbitrary code"))
            with self.assertRaises(Hold):
                prepare_engineering_advice(organ,"defect-1",dict(evidence,source_commit="unknown"))
        with self.assertRaises(Hold):
            prepare_engineering_advice("UNKNOWN","defect-1",evidence)

    def test_unapproved(self):
        for organ,route in [("unknown","free"),("GOLEM","gemini"),("INAIHR","unknown")]:
            with self.assertRaises(Hold):request(organ,route,"a",{})
    def test_request_no_cost(self):
        q=request("CINEMA","gemini-cinema-source-study","x",{"source":"public"})
        self.assertEqual(q["paid_budget"],0);self.assertTrue(q["no_retry"])
    def test_untrusted_runtime(self):
        with self.assertRaises(Hold):require_scope({})
    def test_cinema_gate(self):
        from unittest.mock import Mock
        row={"id":1};proof={"billing_enabled":False,"account_linked":False}
        env={"GITHUB_REPOSITORY":"Hawkar-usls/Janus-Demiurge","GITHUB_REF":"refs/heads/main","GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"10"}
        slot="cinema-gemini-day-2026-12-10-1";name="cinema-gemini-e1-1"
        daily={"schema":"janus.rowan.cinema.daily.v1","utc_day":"2026-12-10","film_id":1,"run_id":"10","max_calls":1,"paid_budget":0}
        r={"schema":"janus.rowan.reservation.v1","provider":"gemini","film_id":1,"run_id":"10","max_calls":1,"paid_budget":0,"no_retry":True,"free_gate":proof}
        def read(p):
            n=slot if slot in p else name;x=daily if n==slot else r
            b=json.dumps(x).encode();return {"path":"key-history/reservations/"+n+".json","content":base64.b64encode(b).decode(),"sha":hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()}
        rec={"run_id":"10","film_id":1,"utc_day":"2026-12-10","free_gate":proof,"daily_reservation":"a"*40,"reservation":"b"*40,"provider_calls":0}
        generate=Mock(return_value={"ok":True});claim=Mock(side_effect=Hold("duplicate"))
        args=dict(row=row,sentences=["public"],rec=rec,key="fixture",oauth="fixture",token="fixture",slot=slot,name=name,read=read,generate=generate,billing=lambda *_:proof,env=env,claim=claim)
        with self.assertRaises(Hold):execute_cinema(**args)
        generate.assert_not_called()
        bad=dict(args,key="gsk_TEST")
        with self.assertRaises(Hold):execute_cinema(**bad)
        generate.assert_not_called()
        claim.side_effect=None;claim.return_value="c"*40
        self.assertEqual(execute_cinema(**args),{"ok":True});generate.assert_called_once();self.assertEqual(rec["provider_calls"],1)
    def test_paid_claim_denied(self):
        with self.assertRaises(Hold):require_scope({"GITHUB_REPOSITORY":"other","GITHUB_REF":"refs/heads/main","GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"1"})
if __name__=="__main__":unittest.main()
