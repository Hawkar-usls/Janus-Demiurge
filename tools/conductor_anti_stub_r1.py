"""Bounded native ANTI-STUB diagnostic and KEY teacher request, no provider call."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from tools.conductor_anti_stub_loader import MonkeyPatcher
from tools.key_external_ai_egress import require_scope
from tools.beacon_external_receiver import seal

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
    from tools.conductor_anti_stub_queue import STATE
    from tools.conductor_anti_stub_federation import scan
    from tools.beacon_external_receiver import check
    previous = json.loads(STATE.read_bytes()) if STATE.exists() else None
    if previous is not None:
        check(previous)
    federation, remote_reports = scan(patcher, previous)
    rows.extend(remote_reports)
    from tools.conductor_anti_stub_historical import replay
    federation["historical_repair_replay"] = replay(federation)
    # The queue consumes all reported suspects, not a fixed defect that might
    # already be repaired. A clean scan must not crash the next cycle.
    receipt = seal({"schema": "janus.conductor.anti_stub.r1.v1", "run_id": os.environ["GITHUB_RUN_ID"],
                    "source_commit": head, "reports": rows, "federation": federation,
                    "status": "STATIC_DIAGNOSTIC_ONLY",
                    "provider_calls": 0, "repair_applied": False, "gradient_updates": 0,
                    "production_authority": False, "gs_delta": 0})
    out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    from tools.conductor_anti_stub_queue import persist
    queue = persist(receipt)
    print(json.dumps({"status":receipt["status"], "source_count":len(rows),
                      "suspects":sum(len(r["findings"]) for r in rows),
                      "queue_sha256":queue["sha256"], "sha256":receipt["sha256"]}))

if __name__ == "__main__":
    main()
