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
from janus_model.extensions import temporal_address as nimb
import importlib.util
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
    p.add_argument("--direction-config", type=Path, required=True)
    p.add_argument("--agape-source", type=Path, required=True)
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
    cfg = json.loads(args.direction_config.read_text())
    assert cfg["global_budget"] == {"max_requests_per_run":28,"max_new_candidates_per_run":48,"max_metadata_bytes_per_run":5000000}
    selected = [r for r in cfg["directions"] if r["id"] == "software_recovery_utility"]
    assert len(selected) == 1 and selected[0]["enabled"] is True
    assert selected[0]["target_repositories"] == ["Hawkar-usls/Janus-Demiurge","Hawkar-usls/janus-meta-registry","Hawkar-usls/Simptomat"]
    assert selected[0]["mirror_lenses"] == ["FORWARD","REVERSE","COUNTEREVIDENCE","CONTROL"]
    raw = args.agape_source.read_bytes()
    assert hashlib.sha256(b"blob "+str(len(raw)).encode()+bytes([0])+raw).hexdigest() == "322a609217f678ae69c5e93d38f58e711441f45c965157bf8322369a4f5608c5"
    spec = importlib.util.spec_from_file_location("reviewed_agape_conductor", args.agape_source)
    agape = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agape)
    proposals = []
    for url in sorted(matches):
        row = matches[url]
        proposal = {"schema":agape.SCHEMA,"proposal_id":beetle.digest(beetle.canonical_bytes(row)),
                    "consent_verified":None,"harm_reviewed":None,"reversible":None,
                    "benefit_evidence_verified":None,"uncertainty_resolved":False,
                    "affected_parties_reviewed":None,"stop_requested":False}
        decision = agape.route(proposal)
        assert decision["phase"] == "HOLD" and decision["authority_delta"] == 0
        assert decision["execution_permitted"] is False and decision["paid_allowed"] is False
        proposals.append({"proposal":proposal,"advisory":decision})
    ledger = nimb.Ledger()
    ledger.append("GENESIS","beetle-recovery-intake",{"parents":[],
        "checkpoint_sha256":nimb.digest({"memory_commit":source,"context_sha256":context["context_sha256"]}),
        "evidence_sha256":nimb.digest({"discoveries":[matches[k] for k in sorted(matches)],"advisories":proposals}),
        "outcome":"OBSERVED"})
    assert nimb.Ledger(ledger.events).tip == ledger.tip
    report = {
        "schema": "janus.monkey_patcher.beetle_intake.v1", "status": "DISCOVERY_INTAKE_VERIFIED__UTILITY_HOLD",
        "memory_commit": source, "processor_sha256": processor, "context_sha256": context["context_sha256"],
        "replayed_batches": n, "scanned_items": count, "unique_relevant_discoveries": len(matches),
        "candidates": [matches[k] for k in sorted(matches)], "director_request": selected[0],
        "director_request_live_delivery": False, "agape_training_rows_admitted": 0, "new_weights": 0,
        "agape_advisories":proposals,"agape_original_advisory_executed":bool(proposals),
        "nimb_journal":ledger.events,"nimb_tip":ledger.tip,"nimb_replay":True,
        "direction_config_sha256":beetle.digest(args.direction_config.read_bytes()),"rowan_live_reservation":False,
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
