"""Atlas R9: source-bound repair-method feedback for existing MonkeyPatcher.
No archived code execution, no generated labels, no auto-application.
"""
import hashlib,json,os,subprocess
from pathlib import Path
from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from tools.beacon_external_receiver import check
from tools.conductor_anti_stub_queue import STATE
from janus_model.outcome_memory import _validate_previous
from restored.monkey_evolution_archive_r1 import validate_record,restore_snapshot
from janus_genesis.monkey_patcher import MonkeyPatcher

MEM=Path("janus_model/state/JANUS_VERIFIED_OUTCOME_MEMORY.json")
ARCH=lane.STATE/"EXTERNAL_EVOLUTION_DGM_R1"/"66ebc90191bc9fca2ad1068f5854ca50e8a20c2fa576ab026979f09c02cae615.json"
DEST=lane.STATE/"ATLAS_R9_REPAIR_METHOD_R1"
def need(ok,msg):
    if not ok:raise ValueError(msg)

def run(parent):
    queue=lane.published(STATE);check(queue)
    need(queue["schema"]=="janus.anti_stub.repair_queue.r2.v1" and queue["production_authority"] is False,"REPAIR_QUEUE")
    records=_validate_previous(MEM)
    eligible=[r for r in records if r["training_eligible"] is True and r["lineage_verified"] is True and r["native_model_selected"] is True]
    old=validate_record(lane.published(ARCH))
    need(old["sha256"]==ARCH.stem,"REPAIR_ARCHIVE")
    target=DEST/(queue["sha256"]+".json")
    if target.is_file():
        r=lane.published(target);lane.verify(r)
        need(r["queue"]==queue["sha256"] and r["authority"] is False,"REPAIR_PREVIOUS")
        return
    # Real before/after bytes from the already verified repair archive.
    # A historical analogy alone never grants permission to apply the repair.
    before=restore_snapshot(old["before"]);after=restore_snapshot(old["after"])
    probes=[MonkeyPatcher.inspect_evolution_archive(ARCH,current_source=b) for b in (before,after)]
    need(probes[0]["source_exact_match"] is True and probes[1]["source_exact_match"] is False
         and all(p["authority"] is False and p["automatic_apply"] is False for p in probes),"REPAIR_ANALOGY_GUARD")
    rows=[]
    for v in queue["queue"]:
        # Unresolved observations and attempts are not training outcomes.
        # Compare exact source hash, not names or unverifiable similarity.
        same=(v.get("repository")==old["source_repository"] and v["path"]==old["target"]
              and v["source_sha256"]==old["before"]["sha256"])
        rows.append({"id":v["id"],"repository":v.get("repository"),"path":v["path"],
            "source_sha256":v["source_sha256"],"attempts":v["attempts"],"state":v["state"],
            "historical_exact_analog":same,"next_required":
                "EGO_REVIEW_AND_FRESH_REPRODUCTION" if same else "SOURCE_BOUND_REPRODUCTION_AND_LINEAGE_LOOKUP"})
    need(len({v["id"] for v in rows})==len(rows),"REPAIR_IDS")
    # No replay of a failed or unobserved candidate as a verified negative.
    # With only the existing small set of verified positives, metric-driven
    # policy selection is withheld pending disjoint actual repair outcomes.
    DEST.mkdir(parents=True,exist_ok=True)
    g1.save_json(target,{"schema":"janus.atlas.r9.repair.method.r1","run":os.environ["GITHUB_RUN_ID"],
        "parent_g1_reference":parent["sha256"],"queue":queue["sha256"],"historical_archive":old["sha256"],
        "historical_guard_probes":probes,"verified_native_outcome_records":[r["record_sha256"] for r in eligible],
        "queue_rows":rows,"repeated_unresolved":sum(v["attempts"]>1 and v["state"].startswith("HOLD") for v in rows),
        "status":"HOLD_DISJOINT_VERIFIED_REPAIR_OUTCOMES",
        "method_optimization":{"scope":"A_EVOLVE_DSPY_INSPIRED_METRIC_CONTRACT_ONLY",
            "metrics":["target_local_verified_repair","independent_regression","protected_behavior_retention","CPU_and_attempts_per_verified_repair"],
            "selection":None,"new_verified_repairs":0,"unresolved_is_negative":False},
        "repair_agent":{"scope":"existing MonkeyPatcher/INDUS source-bound intake","automatic_apply":False,"independent_ego":False},
        "gradient_updates_new":0,"production_promotion":False,"independent_exam":False,"authority":False,"gs_delta":0})
    print("ATLAS_REPAIR_METHOD HOLD_DISJOINT_VERIFIED_REPAIR_OUTCOMES",len(eligible),len(rows),flush=True)
