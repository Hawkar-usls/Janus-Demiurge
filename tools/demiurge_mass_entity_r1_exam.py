#!/usr/bin/env python3
"""Mass Entity R1 bounded A/B: original Scout snapshot/report engines, pinned real inputs.
No model calls, no persistent agent mutations, no promotion or GS claim.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import demiurge_scout_swarm as engine
import demiurge_scout_snapshot_only as snapshot_only

# Existing residents on bounded-size public target repositories.
IDS = ("SCOUT_AURA_ORACLE_01", "SCOUT_INAIHR_03", "SCOUT_DEMIHEAD_08", "SCOUT_AIFC_16")
WORKERS = 2


def one(agent_id, checkout):
    agent = engine.agent_map()[agent_id]
    previous = engine.load_previous_agent_state(agent_id)
    if not previous or previous.get("agent_id") != agent_id:
        raise RuntimeError(f"MISSING_CANONICAL_LINEAGE:{agent_id}")
    snapshot = engine.repository_snapshot(Path(checkout), agent)
    if not snapshot.get("target_commit"):
        raise RuntimeError("MISSING_REAL_COMMIT")
    report = snapshot_only.build_report(
        agent, previous, snapshot, model_status="SKIPPED_POLICY",
        token_fp=hashlib.sha256(os.urandom(32)).hexdigest()[:16],
        failure_reason="policy_hold")
    # Exclude only run-local timestamps and ephemeral token fingerprints.
    report.pop("created_at_utc")
    report.pop("janus_agent_token")
    expected_parent = engine.canonical_hash(previous)
    if report["agent_id"] != agent_id or report["spiral"]["parent_report_sha256"] != expected_parent:
        raise RuntimeError("LINEAGE_MISMATCH")
    return report


def isolated(pair):
    agent_id, checkout = pair
    p = subprocess.run([sys.executable, __file__, "--one", agent_id, checkout],
                       capture_output=True, text=True, check=True, timeout=120)
    return json.loads(p.stdout)


def batch(pair):
    return one(*pair)


def timed(fn, pairs):
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(pool.map(fn, pairs))
    return time.perf_counter() - start, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--one", nargs=2)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.one:
        print(json.dumps(one(*args.one), ensure_ascii=False))
        return
    if not args.output or os.getenv("GITHUB_ACTIONS") != "true":
        raise SystemExit("GITHUB_ACTIONS_ONLY_AND_OUTPUT_REQUIRED")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema": "janus.mass_entity.r1.scout_ab.v1",
              "run_id": os.environ["GITHUB_RUN_ID"], "control_sha": os.environ["GITHUB_SHA"],
              "scope": "REAL_SCOUT_READ_ONLY_SNAPSHOT_AB_NOT_NEURAL_TRAINING",
              "status": "HOLD", "agents_requested": list(IDS), "workers": WORKERS,
              "gs_delta_claimed": 0, "gs_measured": False, "production_promotion": False,
              "model_calls": 0, "full_population_exam": False,
              "timing_scope": "snapshot_and_report_only_excludes_shared_checkout_and_actions_setup",
              "observations": [], "trials": []}
    try:
        with tempfile.TemporaryDirectory(prefix="janus-mass-entity-") as td:
            agents = engine.agent_map()
            pairs = []
            for i, aid in enumerate(IDS):
                agent = agents[aid]
                target, ref = agent["target_repo"], agent["target_ref"]
                if not target.startswith("Hawkar-usls/"):
                    raise RuntimeError("UNAPPROVED_TARGET")
                url = f"https://github.com/{target}.git"
                dest = Path(td) / str(i)
                engine.run(["git", "clone", "--depth", "20", "--branch", ref, url, str(dest)], timeout=180)
                sha = engine.run(["git", "rev-parse", "HEAD"], cwd=dest).strip()
                pairs.append((aid, str(dest)))
                report["observations"].append({"agent_id": aid, "repository": target, "target_sha": sha})
            for trial in range(3):
                # Alternate order to mitigate warm filesystem bias.
                order = (("isolated", isolated), ("batched", batch)) if trial % 2 == 0 else (("batched", batch), ("isolated", isolated))
                results = {name: timed(fn, pairs) for name, fn in order}
                t0, baseline = results["isolated"]
                t1, candidate = results["batched"]
                a = {x["agent_id"]: engine.canonical_hash(x) for x in baseline}
                b = {x["agent_id"]: engine.canonical_hash(x) for x in candidate}
                if set(a) != set(IDS) or a != b:
                    raise RuntimeError("REPORT_OR_IDENTITY_REGRESSION")
                report["trials"].append({"trial": trial+1, "isolated_seconds": t0,
                    "batched_seconds": t1, "speedup": t0/t1, "agent_report_sha256": a,
                    "real_agents_completed_per_arm": len(a), "semantic_parity": True})
            report["status"] = "SCOPED_REPORT_PARITY_PASS__GS_AND_CAPACITY_HOLD"
    except Exception as exc:
        report["error"] = engine.scrub(f"{type(exc).__name__}:{exc}")[:500]
        raise
    finally:
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
