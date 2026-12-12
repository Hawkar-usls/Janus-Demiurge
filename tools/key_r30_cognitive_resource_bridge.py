"""Read-only bridge from actual KEY receipts to R3.6 cognitive resource proposals.
No provider calls, credential reads, execution leases or paid authorizations."""
import json,hashlib,copy,math,sys,unittest
from pathlib import Path
from tools.key_r25_resource_memory import digest as key_digest,check_memory,reserve_transition,PROVIDERS
from tools.key_r29_resource_autonomy import sha as r29_digest
HISTORY="5f20e24147ee772728549a20842a7d0784508ee9"
ROWAN="d1442e6f72348d0871c2e3ed7e687398a76e4992"
REGISTRY="da58a3cdae95d53ca7516d49b873fca7008cdb57"
OBS="key-history/observations/47563231783.json"
CYCLE="key-history/r29/cycles/47565076544.json"
def load(root,path):return json.loads((root/path).read_text())
def verified(d,h,fn=key_digest):
    b={k:v for k,v in d.items() if k!="receipt_sha256"}
    if d.get("receipt_sha256")!=h or fn(b)!=h:raise ValueError("receipt")
    return d
def resources(o,ledger):
    if o["sources"]["rowan"]["summary"]["limit"]!=0 or ledger!={"schema":"pantheon.rowan.global.v1","limit":0,"used":0}:raise ValueError("rowan budget")
    if o["external_execution_authority"] or o["paid_operations_requested"]!=0:raise ValueError("authority")
    return [{"provider":x["provider"],"observed_remaining":x["remaining"],"observed_utc":o["observed_utc"],
             "fresh_authority":False,"execution":"HOLD","reason":"historical read-only meter; no verified account-wide hard cap"}
            for x in o["meter_observations"] if x["status"]=="READ_ONLY_PASS"]
def propose(task,limit,history):
    if task not in ("copy","semantic","mixed","training_intake"):raise ValueError("task")
    if type(limit) not in (int,float) or not math.isfinite(limit) or limit<0:raise ValueError("budget")
    # CPU observations, not externally authorized resources. Forecast only.
    if task in ("mixed","training_intake"):
        return {"task":task,"decision":"HOLD","reason":"no matched historical route / evidence admission","execution_authority":False}
    candidates=[]
    for n,a in history["heldout"].items():
        x=a[task];cost=x["cpu_seconds"]
        if not math.isfinite(cost) or cost<=0 or not 0<=x["correct"]<=x["total"] or x["total"]<=0:raise ValueError("metric")
        candidates.append({"arm":n,"historical_accuracy":x["correct"]/x["total"],"historical_cpu_seconds":cost,
                           "retention_losses":len(history["retention_losses"][n]),"forecast_basis":"R3.5 same family historical aggregate"})
    eligible=[x for x in candidates if not x["retention_losses"] and x["historical_cpu_seconds"]<=limit]
    ranked=sorted(eligible,key=lambda x:(-x["historical_accuracy"],x["historical_cpu_seconds"],x["arm"]))
    return {"task":task,"decision":"PROPOSAL_ONLY" if ranked else "HOLD","candidate":ranked[0] if ranked else None,
            "alternatives":candidates,"budget_cpu_seconds_for_same_batch":limit,"execution_authority":False,
            "prediction_validated":False}
def main(history,ledger,registry,out):
    check_memory(Path("."),history) # actual original KEY R2.5 verifier
    o=verified(load(history,OBS),"1dcfa268b6bc7a25fc3143f4ad8817987443251035bc8d83e34affa0139eb41f")
    c=verified(load(history,CYCLE),"91830cb71090ffcb21fe7f521e13ef6f02b9f9c007f0872922a2fd3ca52ef95b",r29_digest)
    l=load(ledger,"pantheon/ROWAN_GLOBAL.json")
    meters=resources(o,l)
    r=load(registry,"data/JANUS-GEAR-SCORE-R35-COGNITIVE-HOMEOSTASIS-RESULT.json")["actual"]
    # R3.5 uses UTF-8 canonical hash; verify actual embedded report.
    b={k:v for k,v in r.items() if k!="receipt_sha256"}
    h=hashlib.sha256(json.dumps(b,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    assert h==r["receipt_sha256"]=="13858b050773b639bd1683ab7824611612d99b0a3687001504d27c0369f14d38"
    proposals=[propose(k,60,r) for k in ("copy","semantic","mixed","training_intake")]
    # Original KEY budget transition with conservative zero available shadow quota.
    zero={"schema":"janus.rowan.resource.v1","paid_budget_microusd":0,"remaining":dict.fromkeys(PROVIDERS,0),"reservations":{}}
    denied=[]
    for p in sorted(PROVIDERS):
        try:reserve_transition(zero,"r30-"+p,{p:1})
        except ValueError:denied.append(p)
        else:raise AssertionError("unapproved reserve")
    assert len(denied)==4 and not zero["reservations"]
    assert c["training_admitted"] is False and c["result"]["training_admitted"] is False
    memory=load(Path("."),"protocol/KEY_RESOURCE_ROUTE_MEMORY.json")
    report={"schema":"janus.key.r30.cognitive_bridge.v1","source_pins":{"history":HISTORY,"rowan":ROWAN,"registry":REGISTRY},
            "receipt_hashes":[o["receipt_sha256"],c["receipt_sha256"],r["receipt_sha256"]],
            "resource_discovery":{"inventory_count":o["inventory_count"],"meter_observations":meters,"current_quota_confirmed":False},
            "allocation":proposals,"quota_immunity":{"paid_budget":0,"shadow_reservations_refused":denied,"live_global_cap_verified":False},
            "autodidact_access":{"candidate_source":c["result"]["source"],"route":c["route"],"training_admitted":False,"reason":"external unverified evidence"},
            "route_memory":{"records":memory["record_count"],"negative_retained":sum(x["outcome"]=="FAILURE" for x in memory["records"]),
              "r35_candidate_hashes":r["candidate_hashes"],"r35_retention_losses":{n:len(v) for n,v in r["retention_losses"].items()}},
            "provider_calls":0,"paid_operations":0,"live_reservations":0,"training":False,"native_tachyon":False,"native_nimb":False,"native_autodidact":False,
            "execution_authority":False,"production_changed":False,"gs_delta":None,
            "scope":"Original KEY memory verifier and zero-budget transition; historical receipt replay, authored route policy, no prospective validation or live dispatch."}
    report["receipt_sha256"]=key_digest(report)
    out.mkdir(parents=True,exist_ok=False);(out/"report.json").write_text(json.dumps(report,indent=2))
    print("KEY_R30_REPORT "+json.dumps(report),flush=True)
class Tests(unittest.TestCase):
    def setUp(self):
        self.h={"heldout":{"general":{"copy":{"correct":1,"total":2,"cpu_seconds":2}},"bad":{"copy":{"correct":2,"total":2,"cpu_seconds":1}}},"retention_losses":{"general":[],"bad":["lost"]}}
    def test_veto(self):self.assertEqual(propose("copy",3,self.h)["candidate"]["arm"],"general")
    def test_budget(self):self.assertEqual(propose("copy",1,self.h)["decision"],"HOLD")
    def test_mixed(self):self.assertEqual(propose("mixed",1,self.h)["decision"],"HOLD")
    def test_invalid(self):
        for n in (True,float("nan"),-1):
            with self.assertRaises(ValueError):propose("copy",n,self.h)
    def test_bad_receipt(self):
        with self.assertRaises(ValueError):verified({"receipt_sha256":"x"},"x")
    def test_no_authority(self):self.assertFalse(propose("copy",3,self.h)["execution_authority"])
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:main(*(Path(x) for x in sys.argv[2:]))
