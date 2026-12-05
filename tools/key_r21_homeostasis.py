"""KEY R2.1: source-bound runtime observations, not provider execution.
Reuse DADDY queue verifier and GOLEM read-only metering.
ROWAN GLOBAL is the existing NVIDIA-only CAS schema; zero limit denies all.
No lease claims, quota reservation, inference, search, purchases or model writes.
"""
import argparse, collections, hashlib, json, os, re, subprocess, time, unittest
from datetime import datetime, timezone
from pathlib import Path
from daddy_keymaster.git_cas_queue import verify
from tools.golem_r15_federation import manifest, read_meter

REFS={"decision":("refs/remotes/origin/main","janus_model/state/JANUS_LATEST_DECISION.json"),
      "queue":("refs/remotes/origin/key-runtime-queue","state/relay_queue.json"),
      "rowan":("refs/remotes/origin/key-rowan-global","pantheon/ROWAN_GLOBAL.json")}
def digest(raw):return hashlib.sha256(raw).hexdigest()
def read_source(name):
    ref,path=REFS[name]
    sha=subprocess.check_output(["git","rev-parse",ref],timeout=15).decode().strip()
    if not re.fullmatch(r"[a-f0-9]{40}",sha):raise ValueError("source SHA")
    raw=subprocess.check_output(["git","show",sha+":"+path],timeout=15)
    if len(raw)>2_000_000:raise ValueError("source bound")
    return json.loads(raw),{"commit":sha,"sha256":digest(raw),"path":path}
def rowan_state(d):
    if not isinstance(d,dict) or set(d)!={"schema","limit","used"} or d["schema"]!="pantheon.rowan.global.v1":
        raise ValueError("ROWAN schema")
    if type(d["used"]) is not int or type(d["limit"]) is not int or not 0<=d["used"]<=d["limit"]<=16:
        raise ValueError("ROWAN bounds")
    return {"limit":d["limit"],"used":d["used"],"remaining":d["limit"]-d["used"],
            "scope":"NVIDIA_ONLY","billing_verified":False,"execution_authority":False}
def decision_state(d):
    if d.get("schema")!="janus.native_repair_decision.v1" or d.get("native_model_decision") is not True:
        raise ValueError("native decision schema")
    selected=d.get("selected",{})
    # Native repair decisions are not external API requests.
    return {"status":"NO_ACTION" if selected.get("action")=="NO_ACTION" and d.get("status")=="NO_ACTION" else "REVIEW_REQUIRED",
            "external_task_authority":False}
def queue_state(d,now):
    verify(d)
    counts=collections.Counter(t["state"] for t in d["tasks"].values())
    expired=0
    for t in d["tasks"].values():
        if t["state"]=="LEASED":
            deadline=datetime.fromisoformat(t["lease_until"].replace("Z","+00:00"))
            if deadline<=now:expired+=1
    return {"epoch":d["epoch"],"tip_sha256":d["tip_sha256"],"counts":dict(counts),
            "expired_leases":expired,"scope":"EXISTING_BOUNDED_CI_ONLY","external_task_authority":False}
def report(meter=False):
    observed={};now=datetime.now(timezone.utc)
    for name,fn in (("decision",decision_state),("queue",lambda d:queue_state(d,now)),("rowan",rowan_state)):
        try:
            data,source=read_source(name)
            observed[name]={"status":"OBSERVED","source":source,"summary":fn(data)}
        except (OSError,ValueError,TypeError,KeyError,AttributeError,subprocess.SubprocessError):
            observed[name]={"status":"HOLD_SOURCE_INVALID_OR_MISSING"}
    meters=[]
    # Two existing fixed read-only account usage endpoints; never search/infer.
    if meter:
        for p in ("tavily","firecrawl"):
            r=read_meter(p,os.environ)
            meters.append({k:v for k,v in r.items() if k in ("provider","status","http","remaining","plan_credits","plan_used","plan_limit","paygo_used","error_type")})
    out={"schema":"janus.key.r21.observation.v1","observed_utc":now.isoformat(),
         "sources":observed,"meter_observations":meters,"inventory_count":len(manifest()["providers"]),
         "status":"OBSERVATION_ONLY__EXECUTION_HOLD","provider_compute_calls":0,"search_calls":0,
         "paid_operations_requested":0,"quota_reservations":0,"external_execution_authority":False,
         "provider_meter_attempts":len(meters),"independent_snap":False,"gs_delta":None}
    out["receipt_sha256"]=digest(json.dumps(out,sort_keys=True,separators=(",",":")).encode())
    return out
class Tests(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(rowan_state({"schema":"pantheon.rowan.global.v1","limit":0,"used":0})["remaining"],0)
    def test_invalid(self):
        for x in (-1,True,17):
            with self.assertRaises(ValueError):rowan_state({"schema":"pantheon.rowan.global.v1","limit":x,"used":0})
    def test_native_abstention(self):
        self.assertEqual(decision_state({"schema":"janus.native_repair_decision.v1","native_model_decision":True,"selected":{"action":"NO_ACTION"},"status":"NO_ACTION"})["status"],"NO_ACTION")
    def test_no_grant(self):
        self.assertFalse(decision_state({"schema":"janus.native_repair_decision.v1","native_model_decision":True,"selected":{"action":"PROPOSE"},"status":"PROPOSE"})["external_task_authority"])
    def test_empty_queue(self):
        from daddy_keymaster.git_cas_queue import empty
        self.assertEqual(queue_state(empty(),datetime.now(timezone.utc))["counts"],{})
    def test_invalid_queue(self):
        from daddy_keymaster.git_cas_queue import empty
        d=empty();d["tip_sha256"]="f"*64
        with self.assertRaises(ValueError):queue_state(d,datetime.now(timezone.utc))
if __name__=="__main__":
    import sys
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["test","observe","meter"]);p.add_argument("--out",default="key-r21-receipt.json");a=p.parse_args()
    if a.mode=="test":unittest.main(argv=[sys.argv[0]])
    else:
        d=report(a.mode=="meter");Path(a.out).write_text(json.dumps(d,indent=2)+"\n",encoding="utf-8");print(json.dumps(d,indent=2))
