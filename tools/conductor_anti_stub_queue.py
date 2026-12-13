"""Persistent ANTI-STUB -> original INDUS -> MonkeyPatcher -> KEY intake.
A detected pattern is not a verified defect. No arbitrary patch execution.
"""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from tools.conductor_anti_stub_loader import MonkeyPatcher
from tools.beacon_external_receiver import check, seal, sha
from tools.key_external_ai_egress import prepare_engineering_advice
from tools.key_resource_immunity import request_plan

STATE = Path("demiurge/conductor/state/ANTI_STUB_QUEUE_R2.json")
SCHEMA = "janus.anti_stub.repair_queue.r2.v1"
MAX_QUEUE = 512
PER_CYCLE = 2

def historical_audit():
    path = Path("ancestry/anti_stub/JANUS-STUB-AUDIT-R1-2026-12-13.json")
    raw = path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + bytes([0]) + raw).hexdigest()
    if blob != "353edc2c09492b469416e4287ce36d70eea90ee4":
        raise ValueError("HISTORICAL_AUDIT_BLOB")
    return json.loads(raw)

def advance(report, previous=None):
    history = historical_audit()
    patcher = MonkeyPatcher(SimpleNamespace())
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
            repo = diagnostic.get("repository","Hawkar-usls/Janus-Demiurge")
            # Keep existing local IDs; bind remote paths to their actual repository.
            if repo != "Hawkar-usls/Janus-Demiurge":
                identity["repository"] = repo
            key = sha(identity)
            seen.add(key)
            if key not in rows:
                if len(rows) >= MAX_QUEUE:
                    overflow += 1
                    continue
                rows[key] = {**identity, "id":key, "first_run":report["run_id"],
                             "attempts":0, "last_run":None, "state":"SUSPECT_NEEDS_REVIEW"}
            rows[key].update(last_seen_run=report["run_id"], finding=f,
                             diagnostic_sha256=diagnostic["sha256"],
                             repository=repo, source_commit=diagnostic.get("source_commit",report["source_commit"]))
            if (repo == "Hawkar-usls/Janus-Demiurge" and diagnostic["path"] == "restored/monkey_patcher_r2_reviewed.py"
                    and f["symbol"] in ("BasePatch.apply", "BasePatch.revert")
                    and f["kind"] == "CONSTANT_RETURN"):
                # Intentional refusal; no automatically authorized replacement.
                rows[key]["state"] = "HOLD_INTENTIONAL_REFUSAL_REVIEW"

    for key,row in rows.items():
        if key not in seen:
            row["observation_status"] = "NOT_OBSERVED_THIS_CYCLE__NOT_PROOF_OF_REPAIR"
    eligible = [r for k,r in rows.items() if k in seen and r["state"] != "HOLD_INTENTIONAL_REFUSAL_REVIEW"]
    # Avoid starvation and replay: bounded fair attempts across generations.
    eligible.sort(key=lambda r:(r["attempts"],r["kind"]!="CONSTANT_SUCCESS_SUSPECT",r["id"]))
    selected = []
    for row in eligible[:PER_CYCLE]:
        candidate = patcher.prepare_anti_stub_candidate(finding=row["finding"],path=row["path"],
                          source_sha256=row["source_sha256"],diagnostic_sha256=row["diagnostic_sha256"])
        lineage = [v for v in history["findings"] if v.get("source","").startswith("https://github.com/"+row["repository"]+"/blob/main/"+row["path"])]
        if candidate["status"] != "REPAIR_CANDIDATE" or any(candidate["authority"].values()):
            raise ValueError("INDUS_AUTHORITY")
        # Prior R2 only covers admitted membership snapshots. Do not claim a
        # native repair attempt or teacher response on arbitrary new targets.
        brief = {"candidate":candidate,"finding":row["finding"],
                 "source_commit":row["source_commit"],"repository":row["repository"],
                 "lineage_lookup_required":True,
                 "historical_audit_matches":lineage,
                 "historical_lookup_status":"AUDIT_MATCH_ONLY" if lineage else "NO_MATCH_IN_PINNED_AUDIT",
                 "historical_sources":history["historical_sources"],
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
        row.update(observation_status="OBSERVED",attempts=row["attempts"]+1,last_run=report["run_id"],
                   state="HOLD_REPRO_AND_LINEAGE_AND_TEACHER_ADMISSION",
                   indus_candidate_sha256=candidate["repair_candidate_sha256"],
                   key_payload_sha256=key["payload_sha256"])
        selected.append({"id":row["id"],"indus":candidate,"brief":brief,
                         "key_request":key,"key_plan":plan,
                         "native_patch_applied":False,"teacher_response":None})
    return seal({"schema":SCHEMA,"run_id":report["run_id"],"source_commit":report["source_commit"],
                 "diagnostic_sha256":report["sha256"],"parent_sha256":(previous or {}).get("sha256"),
                 "queue":sorted(rows.values(),key=lambda r:r["id"]), "selected":selected,
                 "overflow":overflow,"observed":len(seen),"federation":report.get("federation",{}),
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
