"""Read-only, outcome-unfiltered Actions chronology and temporal negative control.

This is retrospective exploratory analysis; never admits R8 or activates training.
"""
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REPO = "Hawkar-usls/Janus-Demiurge"
OUT = Path("roosters-evidence/chronology")
PAGES = 5

def dt(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)

def persist(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
    with path.with_suffix(path.suffix + ".sha256").open("x") as f:
        f.write(hashlib.sha256(data).hexdigest() + "  " + path.name + "\n")

def fetch(page):
    url = "https://api.github.com/repos/" + REPO + "/actions/runs?" + urlencode({"per_page": 100, "page": page})
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "JANUS-ROOSTERS-chronology"}
    if os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        return response.read()

def score(train, test, with_gap):
    cells = defaultdict(lambda: [0, 0])
    fallback = defaultdict(lambda: [0, 0])
    for r in train:
        key = (r["workflow_id"], r["event"], dt(r["created_at"]).weekday(), dt(r["created_at"]).hour)
        if with_gap:
            key += (r["gap_bucket"],)
        cells[key][int(r["conclusion"] == "failure")] += 1
        fallback[(r["workflow_id"], r["event"])][int(r["conclusion"] == "failure")] += 1
    errors = []
    for r in test:
        key = (r["workflow_id"], r["event"], dt(r["created_at"]).weekday(), dt(r["created_at"]).hour)
        if with_gap:
            key += (r["gap_bucket"],)
        n0, n1 = cells.get(key, fallback.get((r["workflow_id"], r["event"]), [0, 0]))
        p = (n1 + 1) / (n0 + n1 + 2)
        errors.append((p - int(r["conclusion"] == "failure")) ** 2)
    return sum(errors) / len(errors) if errors else None

def main():
    records = {}
    pages = 0
    exhausted = False
    for page in range(1, PAGES + 1):
        raw = fetch(page)
        persist(OUT / "raw" / ("page-%d.json" % page), raw)
        pages += 1
        batch = json.loads(raw)["workflow_runs"]
        if not batch:
            exhausted = True
            break
        for r in batch:
            if not all(r.get(k) for k in ("id", "workflow_id", "event", "created_at", "head_sha", "html_url")):
                raise ValueError("Missing source provenance")
            if r["id"] in records and any(records[r["id"]].get(k) != r.get(k) for k in ("created_at", "head_sha", "conclusion")):
                raise ValueError("Conflicting duplicate GitHub run")
            records[r["id"]] = r
        if len(batch) < 100:
            exhausted = True
            break
    all_rows = sorted(records.values(), key=lambda r: (dt(r["created_at"]), r["id"]))
    eligible = [r for r in all_rows if r.get("conclusion") in ("success", "failure")]
    # Preserve full unfiltered event order, including skipped/cancelled/in-progress.
    previous = {}
    for r in all_rows:
        key = (r["workflow_id"], r["event"])
        earlier = previous.get(key)
        hours = (dt(r["created_at"]) - earlier).total_seconds() / 3600 if earlier else None
        r["gap_bucket"] = "unknown" if hours is None else ("lt1h" if hours < 1 else "1to6h" if hours < 6 else "6to24h" if hours < 24 else "gt24h")
        previous[key] = dt(r["created_at"])
    # A fixed UTC timestamp cut: equal timestamps must never straddle the split.
    split_index = int(len(eligible) * .7)
    cutoff = dt(eligible[split_index]["created_at"]) if len(eligible) > 2 else None
    train = [r for r in eligible if cutoff and dt(r["created_at"]) < cutoff]
    test = [r for r in eligible if cutoff and dt(r["created_at"]) >= cutoff]
    baseline = score(train, test, False)
    extended = score(train, test, True)
    result = {
        "schema": "janus.roosters.unfiltered_chronology/1.0",
        "source": "GitHub Actions REST /actions/runs, no status or conclusion filter",
        "raw_pages_sha256_verified_in_pipeline": pages,
        "pagination_exhausted": exhausted,
        "chronology_left_censored": not exhausted,
        "unique_runs": len(all_rows),
        "eligible_success": sum(r["conclusion"] == "success" for r in eligible),
        "eligible_failure": sum(r["conclusion"] == "failure" for r in eligible),
        "other_conclusions_or_incomplete": len(all_rows) - len(eligible),
        "train_size": len(train), "test_size": len(test),
        "train_latest": train[-1]["created_at"] if train else None,
        "test_earliest": test[0]["created_at"] if test else None,
        "strict_time_boundary": bool(train and test and dt(train[-1]["created_at"]) < dt(test[0]["created_at"])),
        "baseline_brier": baseline,
        "gap_extended_brier": extended,
        "delta_extended_minus_baseline": extended - baseline if baseline is not None and extended is not None else None,
        "interpretation": "EXPLORATORY_ONLY; NOT_INDEPENDENT_SEALED_HOLDOUT",
        "negative_control": "same workflow/event and UTC weekday/hour schedule baseline",
        "caveats": ["Earlier history outside fetched window is missing", "GitHub run list is not a sealed prospective test", "Non-completed events are excluded from labels but retained in preceding-run intervals", "Timestamp is created_at, not job completion time"],
        "scientific_status": "INCONCLUSIVE",
        "r8_admission": "HOLD", "model_training": False, "juxtapose_activation": False
    }
    if not result["strict_time_boundary"]:
        raise ValueError("No strict chronological train/test boundary")
    persist(OUT / "chronology_comparison.json", (json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
