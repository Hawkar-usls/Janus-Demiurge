"""KEY R2: SmartKeyring successor; typed, fail-closed resource scheduling.
Plans only. Never reads secret values or invokes providers. Quota authority
must authenticate observations before passing them to the existing ROWAN ledger.
"""
import json, time, argparse, math, unittest, tempfile
from pathlib import Path
from tools.golem_r15_federation import manifest
from tools.scavenger_r21_atlas import QuotaLedger, choose, Hold

REPO="Hawkar-usls/Janus-Demiurge"
MAX_TASKS=16
def health_transition(previous, outcome, now, retry_after=None):
    """No rotation to evade limits. AUTH and ambiguous outcomes need review."""
    s=dict(previous or {})
    if s.get("state") in ("AUTH_HOLD","UNKNOWN_OUTCOME","REVIEW_HOLD"): return s
    if outcome=="OK":
        if s.get("state")=="COOLDOWN" and now<s.get("until",0): return s
        return {"state":"READY","penalty":max(0,s.get("penalty",0)-1),"last_used":now}
    if outcome=="RATE_LIMIT":
        # Provider reset must be known. Never retry before the reset.
        if type(retry_after) is not int or retry_after<=now:
            return {"state":"REVIEW_HOLD","reason":"unknown_reset"}
        return {"state":"COOLDOWN","until":retry_after,"penalty":s.get("penalty",0)+10,"last_used":now}
    if outcome=="AUTH_ERROR": return {"state":"AUTH_HOLD"}
    if outcome=="QUOTA_EXHAUSTED": return {"state":"REVIEW_HOLD","reason":"fresh_quota_required"}
    return {"state":"UNKNOWN_OUTCOME"}

def schedule(tasks, routes, presence, health, ledger, now, providers=None):
    """Rank bounded tasks and propose reservations; no authorization granted."""
    providers=providers if providers is not None else manifest()["providers"]
    registered={p["id"]:p for p in providers}
    if not isinstance(tasks,list) or len(tasks)>MAX_TASKS: raise Hold("task bound")
    if len({t.get("id") for t in tasks})!=len(tasks): raise Hold("duplicate tasks")
    for t in tasks:
        if not isinstance(t.get("id"),str) or not t["id"] or type(t.get("priority")) is not int or not 0<=t["priority"]<=100: raise Hold("task schema")
    records=[]
    for t in sorted(tasks,key=lambda t:(-t["priority"],t["id"])):
        candidates=[]; blocked={}
        for r in routes:
            pid=r.get("provider"); p=registered.get(pid)
            if not p or p["repo"]!=REPO or t.get("capability") not in p["capabilities"]: continue
            h=health.get(pid,{})
            if presence.get(pid)!="PRESENT": blocked[pid]="CREDENTIAL_UNCONFIRMED";continue
            if h.get("state")!="READY":blocked[pid]=h.get("state","HEALTH_UNKNOWN");continue
            # Respect account-wide cooldowns; alternate credentials do not bypass it.
            if not isinstance(r.get("account_bucket"),str) or not r["account_bucket"] or r["account_bucket"] not in r.get("costs",{}):
                blocked[pid]="ACCOUNT_BUCKET_UNKNOWN";continue
            if any(other.get("account_bucket")==r["account_bucket"] and health.get(other.get("provider"),{}).get("state") in ("COOLDOWN","AUTH_HOLD","UNKNOWN_OUTCOME","REVIEW_HOLD") for other in routes):
                blocked[pid]="SHARED_ACCOUNT_HOLD";continue
            u=r.get("utility")
            if type(u) not in (int,float) or not math.isfinite(u):continue
            # SmartKeyring: penalize previous pressure. ROWAN breaks equal-score ties by route ID.
            candidates.append({**r,"utility":u/(1+max(0,h.get("penalty",0)))})
        # Stable tie-breaking: existing ROWAN choose owns quota/terms/utility decisions.
        # Same task may plan a different provider only before any real invocation.
        result=choose(candidates,ledger,now,baseline_pass=t.get("baseline_pass"),public_input=t.get("public_input"))
        if result.get("status")=="SHADOW_PLAN":
            try:
                ledger.reserve("key-r2:"+t["id"],result["costs"],now)
                result["shadow_reserved"]=True
            except Hold:
                result={"status":"HOLD_RESERVATION"}
        records.append({"task":t["id"],"organ":t.get("organ"),"result":result,"blocked":blocked})
    return {"records":records,"providers_registered":len(registered),"execution_authority":False,"paid_calls":0,"provider_calls":0}

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.l=QuotaLedger(Path(self.tmp.name)/"ledger.sqlite");self.now=100
        self.ps=[{"id":p,"repo":REPO,"capabilities":["reasoning"]} for p in ("a","b")]
        self.routes=[{"provider":p,"route":p,"account_bucket":p,"costs":{p:1},"utility":u,"owner_authorized":True,"terms_reviewed":True,"nonbillable_verified":True,"utility_reviewed":True,"paid_fallback":False,"terms_until":200,"terms_evidence":"a"*64} for p,u in (("a",10),("b",5))]
        for p in ("a","b"):self.l.observe(p,1,90,150,200,"b"*64,reviewed=True)
        self.pres={"a":"PRESENT","b":"PRESENT"};self.h={"a":{"state":"READY"},"b":{"state":"READY"}}
        self.task={"id":"t","priority":10,"organ":"RUBICON","capability":"reasoning","baseline_pass":False,"public_input":True}
    def plan(self,**kw):
        return schedule(kw.get("tasks",[self.task]),kw.get("routes",self.routes),kw.get("presence",self.pres),kw.get("health",self.h),self.l,self.now,self.ps)["records"][0]["result"]
    def test_rank(self):self.assertEqual(self.plan()["route"],"a")
    def test_exhausted_fallback(self):
        self.l.reserve("earlier",{"a":1},100);self.assertEqual(self.plan()["route"],"b")
    def test_cooldown_fallback(self):
        self.h["a"]=health_transition({},"RATE_LIMIT",100,200);self.assertEqual(self.plan()["route"],"b")
    def test_auth_fallback(self):
        self.h["a"]=health_transition({},"AUTH_ERROR",100);self.assertEqual(self.plan()["route"],"b")
    def test_shared_account_hold(self):
        self.h["a"]=health_transition({},"RATE_LIMIT",100,200)
        self.routes[1]["account_bucket"]="a";self.routes[1]["costs"]={"a":1}
        self.assertEqual(self.plan()["status"],"HIBERNATE_REVIEW")
    def test_missing_credentials(self):self.assertEqual(self.plan(presence={})["status"],"HIBERNATE_REVIEW")
    def test_paid_forbidden(self):
        for r in self.routes:r["paid_fallback"]=True
        self.assertEqual(self.plan()["status"],"HIBERNATE_REVIEW")
    def test_private(self):self.assertEqual(self.plan(tasks=[{**self.task,"public_input":False}])["status"],"HOLD_PRIVATE")
    def test_local(self):self.assertEqual(self.plan(tasks=[{**self.task,"baseline_pass":True}])["status"],"LOCAL_SUFFICIENT")
    def test_unknown_reset(self):self.assertEqual(health_transition({},"RATE_LIMIT",100)["state"],"REVIEW_HOLD")
    def test_auth_sticky(self):self.assertEqual(health_transition({"state":"AUTH_HOLD"},"OK",100)["state"],"AUTH_HOLD")
    def test_ambiguous_sticky(self):self.assertEqual(health_transition({"state":"UNKNOWN_OUTCOME"},"OK",100)["state"],"UNKNOWN_OUTCOME")
    def test_no_double_reservation(self):
        self.plan();self.assertEqual(self.plan()["status"],"HOLD_RESERVATION")
    def test_no_task(self):self.assertEqual(schedule([],self.routes,self.pres,self.h,self.l,100,self.ps)["records"],[])

def cycle(out):
    # No task or quota evidence is fabricated; inventory only until a trusted queue
    # and global quota authority exist. Ephemeral local ledger is not global CAS.
    ps=manifest()["providers"]
    with tempfile.TemporaryDirectory() as tmp:
        ledger=QuotaLedger(Path(tmp)/"shadow.sqlite")
        result=schedule([],[],{}, {},ledger,int(time.time()),ps)
    result.update(schema="janus.key.r2.cycle.v1",observed_utc=int(time.time()),
        status="HOLD_NO_TRUSTED_TASK_QUEUE_OR_QUOTA",providers=[{"id":p["id"],"repo":p["repo"],"state":"HOLD_UNVERIFIED","historical_evidence":p["evidence"]} for p in ps],
        cross_runner_state=False,independent_snap=False,gs_delta=None)
    Path(out).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    import sys
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["test","cycle"]);p.add_argument("--out",default="key-cycle.json");a=p.parse_args()
    if a.mode=="test": unittest.main(argv=[sys.argv[0]])
    else:cycle(a.out)
