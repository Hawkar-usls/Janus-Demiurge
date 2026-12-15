"""R2.8E: conservative diagnostic recovery, not probability or authority."""
import argparse
import json
from pathlib import Path
from tools.beacon_atomic_cas import DIR,bundle,verify,git
from tools.beacon_external_receiver import LINES,epoch,seal
from tools.beacon_sensory_feedback import SEED
from tools.beacon_sensory_metacognition import diagnose,CORROBORATED

LOSS_COUNT=2
RECOVERY_COUNT=3

def profile(records,line):
    rows=sorted(((k,r) for k,r in records.items() if k!=SEED),
                key=lambda kv:(epoch(kv[1]["observation"]["observed_at_utc"]),kv[0]))
    seen={}; high=None; loss=0; loss_boundary=None; recovery=[]; state="INSUFFICIENT_EVIDENCE"
    conflicts=[]; duplicates=0; stale=0; episodes=0; recovered=0; informative=0
    for key,r in rows:
        x=r["observation"]; obs=x["lines"][line]; q=r["crosscheck"][line]
        if obs["status"]=="UNKNOWN":
            loss+=1
            if loss>=LOSS_COUNT and state!="CONFLICT_HOLD":
                if state not in ("DEGRADED","RECOVERING"):episodes+=1
                state="DEGRADED";recovery=[];loss_boundary=epoch(x["observed_at_utc"])
            continue
        informative+=1;loss=0
        if q["status"] not in CORROBORATED:continue
        run=q["run_id"]; completed=epoch(q["completed_at"])
        if run in seen:
            if seen[run]!=completed:
                conflicts.append({"run_id":run,"uuid":key,"reason":"COMPLETION_TIME_CONFLICT"})
                state="CONFLICT_HOLD";recovery=[]
            else:duplicates+=1
            continue
        seen[run]=completed
        if high is not None and completed<=high:
            stale+=1;continue
        high=completed
        if state=="CONFLICT_HOLD":continue
        if state in ("DEGRADED","RECOVERING"):
            if loss_boundary is not None and completed<=loss_boundary:
                stale+=1;continue
            recovery.append(run)
            state="RECOVERING"
            if len(recovery)>=RECOVERY_COUNT:
                state="RECOVERY_CANDIDATE";recovered+=1
        elif state=="INSUFFICIENT_EVIDENCE":
            state="CORROBORATION_OBSERVED"
    return {"state":state,"delivered_non_seed":len(rows),"informative":informative,
            "distinct_corroborated_runs":len(seen),"duplicate_confirmations":duplicates,
            "nonadvancing_completions":stale,"consecutive_delivered_unknown":loss,
            "degradation_episodes":episodes,"recovery_candidate_episodes":recovered,
            "recovery_run_ids":recovery,"conflicts":conflicts,"completion_highwater_epoch":high,
            "loss_boundary_epoch":loss_boundary,"source_independence":None,"organ_health_probability":None}

def evaluate(files,head):
    diagnostic=diagnose(files,head)
    s,_=verify(files)
    return seal({"schema":"janus.beacon.adaptive.sensory.trust.v1",
                 "state_commit":head,"diagnostic_sha256":diagnostic["sha256"],
                 "receiver_root":s["sha256"],
                 "thresholds":{"delivered_unknown":LOSS_COUNT,"new_advancing_runs":RECOVERY_COUNT},
                 "lines":{line:profile(s["records"],line) for line in LINES},
                 "scope":"DELIVERED_NON_SEED_SAMPLE_ONLY",
                 "independent_source_proof":None,"scheduled_slot_availability":None,
                 "authority":False,"learning_authorized":False,"production":False})

def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);a=p.parse_args()
    print("BEACON_ADAPTIVE_SENSORY_TRUST",json.dumps(evaluate(bundle(a.repo/DIR),git(a.repo,"rev-parse","HEAD")),sort_keys=True),flush=True)

if __name__=="__main__":main()
