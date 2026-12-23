"""Read-only offline temporal analysis of exported GitHub Actions runs."""
import argparse
import datetime as dt
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def parse_time(value):
    if not isinstance(value, str):
        return None
    try:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(dt.timezone.utc)
    except (ValueError, TypeError):
        return None


def analyze(payload, source_sha256):
    runs = payload.get("workflow_runs", []) if isinstance(payload, dict) else payload
    if not isinstance(runs, list):
        raise ValueError("expected workflow_runs array")
    by_workflow = defaultdict(list)
    rejected = []
    for index, run in enumerate(runs):
        if not isinstance(run, dict):
            rejected.append({"index": index, "reason": "not_object"})
            continue
        created = parse_time(run.get("created_at"))
        if created is None or not run.get("id") or not run.get("head_sha"):
            rejected.append({"index": index, "reason": "missing_id_sha_or_valid_created_at"})
            continue
        by_workflow[str(run.get("name") or run.get("workflow_id") or "UNKNOWN")].append((created, run))
    observations = []
    for name, records in sorted(by_workflow.items()):
        records.sort(key=lambda item: (item[0], str(item[1]["id"])))
        for i, (created, run) in enumerate(records):
            prev = records[i - 1] if i else None
            delta = round((created - prev[0]).total_seconds(), 3) if prev else None
            observations.append({
                "workflow": name, "run_id": str(run["id"]), "run_url": run.get("html_url"),
                "head_sha": run["head_sha"], "created_at": created.isoformat(),
                "status": run.get("status"), "conclusion": run.get("conclusion"),
                "seconds_since_previous_start": delta,
                "observation": "failed_run" if run.get("conclusion") == "failure" else "non_failure_or_unknown",
                "hypothesis": "Temporal clustering may correlate with outcomes; causality not established.",
                "evaluation_status": "INCONCLUSIVE", "r8_admitted": False,
            })
    return {
        "schema": "janus.roosters.temporal_observations/1.0",
        "contract": "JANUS-ROOSTERS-JUXTAPOSE-TEMPORAL-INTELLIGENCE-v1.0",
        "source_sha256": source_sha256, "read_only": True,
        "evidence_class": "UNVERIFIED_OBSERVATION", "r8_admission": "HOLD",
        "juxtapose_activation": False, "model_training": False,
        "observations": observations, "rejected": rejected,
        "limitations": ["Timing correlation is not causality", "No independent MAAT",
                        "No outcome inferred from missing conclusion", "No automatic Meta Registry write"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    result = analyze(json.loads(raw), hashlib.sha256(raw).hexdigest())
    if args.output.exists():
        parser.error("output exists; historical receipts must not be overwritten")
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
