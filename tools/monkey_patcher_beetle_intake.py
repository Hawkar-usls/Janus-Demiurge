#!/usr/bin/env python3
"""Read-only bridge from original BEETLE discovery memory to recovery research.

Discovery is not a utility label or execution instruction. No candidate code,
source URL, tool invocation or patch is executed; no model/production change.
"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import beetle_runtime_consumer as beetle
from tools import demiurge_beetle_director as director
from daddy_keymaster import broker

MAX_BATCHES = 10000
TOPICS = {
    "membership": ("concurrent modification", "iterator invalidation", "collection mutation", "event dispatch"),
    "cache": ("cache invalidation", "stale cache", "cache consistency"),
    "replay": ("idempotence", "duplicate processing", "replay protection", "exactly once"),
    "interface": ("api compatibility", "interface compatibility", "dependency conflict"),
    "recovery": ("program repair", "automated program repair", "fault localization", "bug reproduction", "regression test", "runtime recovery"),
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--memory", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    memory = args.memory
    runtime = memory / "data/beetle-runtime"
    inbox = memory / "data/beetle-inbox"
    source = subprocess.check_output(["git", "-C", str(memory), "rev-parse", "HEAD"], text=True).strip()
    assert re.fullmatch(r"[0-9a-f]{40}", source)
    policy = broker.check_policy(broker.load(ROOT / "daddy_keymaster/POLICY.json"))
    assert policy["paid_resources"] is False and policy["providers"]["github_actions"]["free_only"] is True
    context = beetle.load_context(runtime / "CONTEXT.json")
    cursor, _ = beetle._read(runtime / "PROCESSING_ACK.json", 100000)
    processor = beetle.digest(Path(beetle.__file__).read_bytes())
    assert cursor["schema"] == beetle.CURSOR_SCHEMA and cursor["status"] == beetle.STATUS
    assert cursor["target_repository"] == beetle.REPOSITORY and cursor["processor_sha256"] == processor
    n = cursor["last_sequence"]
    assert type(n) is int and 0 < n <= MAX_BATCHES and n == context["last_processed_sequence"]
    receipt_paths = sorted((runtime / "receipts").glob("*.json"))
    result_paths = sorted((runtime / "results").glob("*.json"))
    assert len(receipt_paths) == n == len(result_paths)
    receipts = [beetle._read(path, 100000)[0] for path in receipt_paths]
    receipts.sort(key=lambda r: r["sequence"])
    results = []
    matches = {}
    count = 0
    for i, rec in enumerate(receipts, 1):
        assert rec["sequence"] == i and beetle._hex(rec["batch_id"], 20)
        entry = {"batch_id": rec["batch_id"], "sequence": i, "sha256": rec["input_sha256"]}
        result, receipt = beetle._validate_saved(runtime, entry, processor)
        packet, raw = beetle._read(inbox / "batches" / (entry["batch_id"] + ".json"), 4000000)
        assert beetle.digest(raw) == entry["sha256"]
        assert beetle.triage(packet, entry, processor) == result
        results.append(result)
        for row in result["items"]:
            count += 1
            title = row["title"].casefold()
            topics = sorted(k for k, terms in TOPICS.items() if any(term in title for term in terms))
            if topics:
                url = row["source_url"]
                matches.setdefault(url, {"title": row["title"], "source_url": url, "topics": topics,
                    "batch_id": entry["batch_id"], "sequence": i, "candidate_id": row["candidate_id"],
                    "input_sha256": entry["sha256"], "result_sha256": receipt["result_sha256"],
                    "status": "DISCOVERY_ONLY__UTILITY_UNKNOWN"})
    assert cursor["batch_id"] == receipts[-1]["batch_id"]
    assert cursor["receipt_sha256"] == beetle.digest((runtime / "receipts" / (cursor["batch_id"] + ".json")).read_bytes())
    assert beetle._context(results, n) == context
    cfg = director.load(str(ROOT / "beetle/DEMIURGE_BEETLE_DIRECTIVES.json"))
    desires = director.load(str(ROOT / "beetle/JANUS_DESIRES.json"))
    requests = director.clean_adhoc(desires["ad_hoc"], set(cfg["allowed_target_repositories"]), "monkey_recovery_research")
    selected = [r for r in requests if r["id"] == "demiurge_monkey_patcher_recovery_utility"]
    assert len(selected) == 1 and beetle.REPOSITORY in selected[0]["target_repositories"]
    report = {
        "schema": "janus.monkey_patcher.beetle_intake.v1", "status": "DISCOVERY_INTAKE_VERIFIED__UTILITY_HOLD",
        "memory_commit": source, "processor_sha256": processor, "context_sha256": context["context_sha256"],
        "replayed_batches": n, "scanned_items": count, "unique_relevant_discoveries": len(matches),
        "candidates": [matches[k] for k in sorted(matches)], "director_request": selected[0],
        "director_request_live_delivery": False, "agape_training_rows_admitted": 0, "new_weights": 0,
        "key_policy_sha256": broker.sha(policy), "paid_calls": 0, "authority_delta": 0,
        "production_admission": False, "gear_score_delta": 0,
        "limits": ["Title filter is discovery triage, not relevance or benefit proof.",
                   "External findings need independent review and paired original/modified execution.",
                   "The request is configured in the candidate branch; no live delivery claim.",
                   "Existing KEY policy and BEETLE scheduling limits remain unchanged."]}
    report["sha256"] = beetle.digest(beetle.canonical_bytes(report))
    args.out.write_bytes(beetle.canonical_bytes(report) + b"\n")
    print("MONKEY_BEETLE_RESULT " + json.dumps({k:report[k] for k in ("status","memory_commit","replayed_batches","scanned_items","unique_relevant_discoveries","agape_training_rows_admitted","new_weights","sha256")}, sort_keys=True))

if __name__ == "__main__":
    main()
