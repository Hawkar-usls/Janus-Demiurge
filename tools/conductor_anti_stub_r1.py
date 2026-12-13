"""Bounded native ANTI-STUB diagnostic and KEY teacher request, no provider call."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from janus_genesis.monkey_patcher import MonkeyPatcher
from tools.key_external_ai_egress import prepare_engineering_advice, require_scope
from tools.beacon_external_receiver import seal
from tools.key_resource_immunity import request_plan
from tools.beacon_external_receiver import check

TARGETS = ("core.py", "subconscious.py", "tachyon_bridge.py",
           "janus_genesis/module_integrator.py", "janus_genesis/monkey_patcher.py",
           "restored/monkey_patcher_r2_reviewed.py")

def need(ok, reason):
    if not ok:
        raise ValueError(reason)

def main():
    require_scope(os.environ)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], timeout=10, text=True).strip()
    need(head == os.environ["JANUS_ANTI_STUB_SOURCE_SHA"], "FROZEN_SOURCE_CHANGED")
    patcher = MonkeyPatcher(SimpleNamespace())
    rows = []
    for path in TARGETS:
        raw = subprocess.check_output(["git", "show", head + ":" + path], timeout=10)
        need(raw == Path(path).read_bytes(), "WORKTREE_SOURCE_DRIFT")
        rows.append(patcher.inspect_anti_stub(path=path, source_bytes=raw))
    report = next(r for r in rows if r["path"] == "janus_genesis/module_integrator.py")
    findings = [x for x in report["findings"] if x["symbol"] in ("BaseModule.load_state", "BaseModule.save_state")]
    need(bool(findings), "TARGET_DIAGNOSIS_CHANGED")
    # The existing R2 admitted patches concern membership snapshots, not this
    # state-persistence contract. A static suspect is not a verified defect.
    brief = {"source_commit": head, "path": report["path"],
             "source_sha256": report["source_sha256"], "diagnostic_sha256": report["sha256"],
             "findings": findings, "native_repair_status": "NO_ADMITTED_R2_REPAIR_FOR_THIS_CONTRACT",
             "task": "Determine whether concrete stateful subclasses inherit empty persistence methods; propose a falsification test, not a patch application.",
             "historical_reference": "Hawkar-usls/janus-meta-registry:data/JANUS-STUB-AUDIT-R1-2026-12-13.json"}
    task = "anti-stub-r1-" + report["sha256"][:24]
    key = prepare_engineering_advice("MONKEYPATCHER", task, brief)
    plan = request_plan("module:MONKEYPATCHER", "code", task)
    check(plan)
    need(key["provider_calls"] == 0 and key["paid_budget"] == 0
         and key["execution_authority"] is False and plan["execution_authority"] is False
         and plan["paid_budget"] == 0, "KEY_AUTHORITY")
    receipt = seal({"schema": "janus.conductor.anti_stub.r1.v1", "run_id": os.environ["GITHUB_RUN_ID"],
                    "source_commit": head, "reports": rows, "brief": brief, "key_request": key,
                    "key_plan": plan, "teacher_status": key["status"],
                    "status": "STATIC_DIAGNOSTIC_AND_KEY_PLAN_ONLY",
                    "provider_calls": 0, "repair_applied": False, "gradient_updates": 0,
                    "production_authority": False, "gs_delta": 0})
    out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    from tools.conductor_anti_stub_queue import persist
    persist(receipt)
    print(json.dumps({"status":receipt["status"], "source_count":len(rows),
                      "suspects":sum(len(r["findings"]) for r in rows),
                      "teacher_status":key["status"], "sha256":receipt["sha256"]}))

if __name__ == "__main__":
    main()
