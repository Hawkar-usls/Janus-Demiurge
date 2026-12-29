"""Read-only, leakage-aware temporal baseline comparison for authentic Actions records.

Temporal holdout by created_at, grouping by workflow/event; no R8 admission.
This is an exploratory retrospective check, not independent attestation.
"""
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("roosters-evidence/comparison")


def stamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def verified_records():
    records = {}
    conflicts = []
    files = sorted((ROOT / "api").glob("*.json"))
    for path in files:
        raw = path.read_bytes()
        expected = (path.with_suffix(path.suffix + ".sha256")).read_text().split()[0]
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("SHA256 mismatch: " + str(path))
        for r in json.loads(raw)["workflow_runs"]:
            if r.get("conclusion") not in ("success", "failure"):
                continue
            key = r["id"]
            if key in records and (records[key]["created_at"], records[key]["conclusion"], records[key]["head_sha"]) != (r["created_at"], r["conclusion"], r["head_sha"]):
                conflicts.append(key)
            records[key] = r
    if conflicts:
        raise ValueError("Conflicting duplicate run IDs: " + repr(conflicts))
    return sorted(records.values(), key=lambda r: (stamp(r["created_at"]), r["id"])), len(files)


def predict(train, test, include_gap):
    # Laplace-smoothed empirical rates. Baseline includes workflow/event and
    # UTC weekday/hour; extended model adds within-workflow preceding-run gap.
    counts = defaultdict(lambda: [0, 0])
    for r in train:
        t = stamp(r["created_at"])
        key = (r["workflow_id"], r.get("event"), t.weekday(), t.hour)
        if include_gap:
            key += (r["gap_bucket"],)
        counts[key][int(r["conclusion"] == "failure")] += 1
    # fallback to workflow/event rates if time cells have no support
    fallback = defaultdict(lambda: [0, 0])
    for r in train:
        fallback[(r["workflow_id"], r.get("event"))][int(r["conclusion"] == "failure")] += 1
    predictions = []
    for r in test:
        t = stamp(r["created_at"])
        key = (r["workflow_id"], r.get("event"), t.weekday(), t.hour)
        if include_gap:
            key += (r["gap_bucket"],)
        n0, n1 = counts.get(key, fallback.get((r["workflow_id"], r.get("event")), [0, 0]))
        p = (n1 + 1) / (n0 + n1 + 2)
        y = int(r["conclusion"] == "failure")
        predictions.append((p - y) ** 2)
    return sum(predictions) / len(predictions) if predictions else None


def main():
    rows, pages = verified_records()
    seen = {}
    for r in rows:
        group = (r["workflow_id"], r.get("event"))
        prior = seen.get(group)
        gap = (stamp(r["created_at"]) - prior).total_seconds() / 3600 if prior else None
        r["gap_bucket"] = "first" if gap is None else ("lt1h" if gap < 1 else "1to6h" if gap < 6 else "6to24h" if gap < 24 else "gt24h")
        seen[group] = stamp(r["created_at"])
    # Strict chronological split; no future labels in training.
    cut = int(len(rows) * 0.7)
    train, test = rows[:cut], rows[cut:]
    baseline = predict(train, test, False)
    extended = predict(train, test, True)
    group_counts = Counter((r["workflow_id"], r.get("event")) for r in train)
    covered = sum(group_counts[(r["workflow_id"], r.get("event"))] > 0 for r in test)
    receipt = {
        "schema": "janus.roosters.temporal_baseline/1.0",
        "source_sha256_pages_verified": pages,
        "unique_runs": len(rows),
        "failures": sum(r["conclusion"] == "failure" for r in rows),
        "successes": sum(r["conclusion"] == "success" for r in rows),
        "train_size": len(train), "holdout_size": len(test),
        "train_latest_created_at": train[-1]["created_at"] if train else None,
        "holdout_earliest_created_at": test[0]["created_at"] if test else None,
        "holdout_seen_workflow_event_count": covered,
        "baseline_brier": baseline, "gap_extended_brier": extended,
        "delta_brier_extended_minus_baseline": (extended - baseline) if baseline is not None and extended is not None else None,
        "baseline_features": ["workflow_id", "event", "UTC weekday", "UTC hour"],
        "additional_feature": "elapsed time since preceding observed run in same workflow/event",
        "caveat": "API pagination is outcome-filtered; observed predecessor gaps are censored by collection limits and may not represent real consecutive runs. Chronological holdout is retrospective and not independently sealed. Sparse cells fall back to workflow/event frequencies.",
        "scientific_status": "INCONCLUSIVE", "independent_attestation": "PENDING",
        "r8_admission": "HOLD", "model_training": False, "juxtapose_activation": False
    }
    target = ROOT / "temporal_baseline.json"
    raw = (json.dumps(receipt, indent=2) + "\n").encode()
    with target.open("xb") as f:
        f.write(raw)
    with target.with_suffix(".json.sha256").open("x") as f:
        f.write(hashlib.sha256(raw).hexdigest() + "  " + target.name + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
