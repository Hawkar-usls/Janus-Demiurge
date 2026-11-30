"""R2.8D: read-only, sample-conditional sensor diagnostics.
No transport attestation, confidence in organ health, or learning authority.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from tools.beacon_atomic_cas import DIR, bundle, verify, git
from tools.beacon_external_receiver import LINES, seal, epoch
from tools.beacon_sensory_feedback import SEED

CORROBORATED={"CORROBORATED_COMPLETION_ONLY","CORROBORATED_STATUS_SHADOW"}

def ratio(n,d):
    return {"numerator":n,"denominator":d,"value":n/d if d else None}

def summarize(records):
    coverage=Counter(v["observation"]["coverage"]["api_status"] for v in records.values())
    lines={}
    for line in LINES:
        c=Counter()
        runs=set()
        for rec in records.values():
            obs=rec["observation"]["lines"][line]
            q=rec["crosscheck"][line]
            status=q["status"]
            if obs["status"]=="UNKNOWN":
                if status!="UNKNOWN_NO_LABEL":raise ValueError("UNKNOWN_BINDING")
                c["unknown"]+=1
            else:
                c["informative"]+=1
                if status in CORROBORATED:
                    if obs["status"] not in ("SCHEDULE_OK","SCHEDULE_SILENCE") or obs.get("run_id")!=q["run_id"] or abs(epoch(obs["reported_at"])-epoch(q["completed_at"]))>2:
                        raise ValueError("COMPLETION_BINDING")
                    c["corroborated"]+=1
                    runs.add(q["run_id"])
                elif status=="UNCORROBORATED_NO_LABEL":
                    c["uncorroborated"]+=1
                elif status=="ACTIVE_REPORTED_NO_LABEL":
                    c["active_no_label"]+=1
                else:raise ValueError("CROSSCHECK_CLASS")
        n=len(records)
        lines[line]={"unknown":c["unknown"],"informative":c["informative"],
                     "corroborated":c["corroborated"],"uncorroborated":c["uncorroborated"],
                     "active_no_label":c["active_no_label"],"distinct_completed_run_ids":len(runs),
                     "informative_among_received":ratio(c["informative"],n),
                     "corroborated_among_informative":ratio(c["corroborated"],c["informative"])}
    return {"received":len(records),"coverage":{k:coverage[k] for k in ("OK","PARTIAL","UNAVAILABLE")},
            "all_unknown":sum(all(z["status"]=="UNKNOWN" for z in v["observation"]["lines"].values()) for v in records.values()),
            "lines":lines}

def diagnose(files,head):
    s,f=verify(files)
    records=s["records"]
    summary=summarize(records)
    no_seed=summarize({k:v for k,v in records.items() if k!=SEED})
    learning={}
    for line in LINES:
        updates=f["lines"][line]["updates"]
        scores=f["lines"][line]["prospective"]
        run_ids={}
        for u in updates:
            rec=records[u["external_run_id"]]
            obs=rec["observation"]["lines"][line];q=rec["crosscheck"][line]
            if u["external_run_id"]==SEED or obs["status"]=="UNKNOWN" or q["status"] not in CORROBORATED or q["run_id"]!=u["run_id"] or epoch(q["completed_at"])!=u["completion"] or q["importer_receipt_sha256"]!=u["importer_receipt_sha256"] or u["run_id"] in run_ids:
                raise ValueError("LEARNING_ORIGIN")
            run_ids[u["run_id"]]=u["completion"]
        if len({z["run_id"] for z in scores})!=len(scores) or any(run_ids.get(z["run_id"])!=z["actual"] for z in scores):
            raise ValueError("SCORE_ORIGIN")
        learning[line]={"updates":len(updates),"prospective_scores":len(scores)}
    return seal({"schema":"janus.beacon.sensory.metacognition.v1","state_commit":head,
                 "receiver_root":s["sha256"],"feedback_root":f["sha256"],
                 "received_sample":summary,"non_seed_sample":no_seed,"learning":learning,
                 "scheduled_slot_availability":None,"transport_attestation":None,
                 "organ_health_probability":None,"scope":"DELIVERED_SAMPLE_ONLY",
                 "authority":False,"production":False,"learning_authorized":False})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    a=p.parse_args()
    report=diagnose(bundle(a.repo/DIR),git(a.repo,"rev-parse","HEAD"))
    print("BEACON_SENSORY_METACOGNITION",json.dumps(report,sort_keys=True),flush=True)

if __name__=="__main__":main()
