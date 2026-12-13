"""Persistent ANTI-STUB -> original INDUS -> MonkeyPatcher -> KEY intake.
A detected pattern is not a verified defect. No arbitrary patch execution.
"""
import hashlib
import json
import os
from pathlib import Path
from restored.indus_repair_candidate import build
from tools.beacon_external_receiver import check, seal, sha
from tools.key_external_ai_egress import prepare_engineering_advice
from tools.key_resource_immunity import request_plan

STATE = Path("demiurge/conductor/state/ANTI_STUB_QUEUE_R2.json")
SCHEMA = "janus.anti_stub.repair_queue.r2.v1"
MAX_QUEUE = 512
PER_CYCLE = 2

def advance(report, previous=None):
    check(report)
    if report.get("schema") != "janus.conductor.anti_stub.r1.v1" or report.get("production_authority") is not False:
        raise ValueError("DIAGNOSTIC_SCOPE")
    if previous is not None:
        check(previous)
        if previous.get("schema") != SCHEMA or previous.get("production_authority") is not False:
            raise ValueError("QUEUE_SCOPE")
        if previous["run_id"] == report["run_id"]:
            if previous["diagnostic_sha256"] != report["sha256"]:
                raise ValueError("RUN_REPLAY_CHANGED_DIAGNOSTIC")
            return previous
    rows = {r["id"]:dict(r) for r in (previous or {}).get("queue", [])}
    seen = set()
    overflow = 0
    for diagnostic in report["reports"]:
        check(diagnostic)
        if diagnostic["scope"] != "UNRESOLVED_REACHABILITY":
            continue
        for f in diagnostic["findings"]:
            identity = {"path":diagnostic["path"], "symbol":f["symbol"],
                        "source_sha256":diagnostic["source_sha256"],"kind":f["kind"]}
            key = sha(identity)
            seen.add(key)
            if key not in rows:
                if len(rows) >= MAX_QUEUE:
                    overflow += 1
                    continue
                rows[key] = {**identity, "id":key, "first_run":report["run_id"],
                             "attempts":0, "last_run":None, "state":"SUSPECT_NEEDS_REVIEW"}
            rows[key].update(last_seen_run=report["run_id"], finding=f,
                             diagnostic_sha256=diagnostic["sha256"])
    for key,row in rows.items():
        if key not in seen:
            row["state"] = "NOT_OBSERVED_THIS_CYCLE__NOT_PROOF_OF_REPAIR"
    eligible = [r for k,r in rows.items() if k in seen]
    # Avoid starvation and replay: bounded fair attempts across generations.
    eligible.sort(key=lambda r:(r["attempts"],r["kind"]!="CONSTANT_SUCCESS_SUSPECT",r["id"]))
    selected = []
    for row in eligible[:PER_CYCLE]:
        candidate = build(module_key="anti_stub",source_sha256=row["source_sha256"],
                          failure_receipt_sha256=row["diagnostic_sha256"],
                          reason="Static suspect "+row["kind"]+" "+row["symbol"]+
                          "; establish reachability and reproduce a behavioral defect before repair.",
                          target_path=row["path"])
        if candidate["status"] != "REPAIR_CANDIDATE" or any(candidate["authority"].values()):
            raise ValueError("INDUS_AUTHORITY")
        # Prior R2 only covers admitted membership snapshots. Do not claim a
        # native repair attempt or teacher response on arbitrary new targets.
        brief = {"candidate":candidate,"finding":row["finding"],
                 "source_commit":report["source_commit"],
                 "lineage_lookup_required":True,
                 "historical_reference":"Hawkar-usls/janus-meta-registry:data/JANUS-STUB-AUDIT-R1-2026-12-13.json",
                 "native_status":"HOLD_NO_ADMITTED_REPAIR_FOR_SUSPECT",
                 "request":"Review reachability, historic implementation and minimal independent functional exam. No code application."}
        task = "anti-stub-"+row["id"][:24]
        plan = request_plan("module:MONKEYPATCHER","code",task)
        check(plan)
        key = prepare_engineering_advice("MONKEYPATCHER",task,brief)
        if (plan["execution_authority"] is not False or key["execution_authority"] is not False
                or plan["paid_budget"] != 0 or key["paid_budget"] != 0 or key["provider_calls"] != 0):
            raise ValueError("KEY_AUTHORITY")
        row.update(attempts=row["attempts"]+1,last_run=report["run_id"],
                   state="HOLD_REPRO_AND_LINEAGE_AND_TEACHER_ADMISSION",
                   indus_candidate_sha256=candidate["repair_candidate_sha256"],
                   key_payload_sha256=key["payload_sha256"])
        selected.append({"id":row["id"],"indus":candidate,"brief":brief,
                         "key_request":key,"key_plan":plan,
                         "native_patch_applied":False,"teacher_response":None})
    return seal({"schema":SCHEMA,"run_id":report["run_id"],"source_commit":report["source_commit"],
                 "diagnostic_sha256":report["sha256"],"parent_sha256":(previous or {}).get("sha256"),
                 "queue":sorted(rows.values(),key=lambda r:r["id"]), "selected":selected,
                 "overflow":overflow,"observed":len(seen),
                 "status":"QUEUED_FOR_REVIEW__REPAIR_NOT_PROVEN" if selected else "HOLD_NO_SELECTED_SUSPECTS",
                 "provider_calls":0,"verified_repairs":0,"gradient_updates":0,"production_authority":False,"gs_delta":0})

def persist(report):
    previous = json.loads(STATE.read_bytes()) if STATE.exists() else None
    result = advance(report, previous)
    STATE.parent.mkdir(parents=True,exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,STATE)
    print(json.dumps({"anti_stub_queue":result["status"],"observed":result["observed"],
                      "selected":len(result["selected"]),"overflow":result["overflow"],
                      "sha256":result["sha256"]}))
    return result
