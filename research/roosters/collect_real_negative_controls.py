"""Read-only collection of authentic failed and successful Actions runs.

No synthetic observations, no training, no modification of JUXTAPOSE.
Records exact GitHub API bytes and hashes; scientific comparison stays HOLD.
"""
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REPO = "Hawkar-usls/Janus-Demiurge"
OUT = Path("roosters-evidence/comparison")


def get(url):
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "JANUS-ROOSTERS-readonly"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        return response.read()


def write_immutable(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(raw)
    with path.with_suffix(path.suffix + ".sha256").open("x") as f:
        f.write(hashlib.sha256(raw).hexdigest() + "  " + path.name + "\n")


def main():
    all_runs = []
    for conclusion in ("failure", "success"):
        for page in (1, 2, 3):
            url = "https://api.github.com/repos/" + REPO + "/actions/runs?" + urlencode({"status": conclusion, "per_page": 100, "page": page})
            raw = get(url)
            write_immutable(OUT / "api" / f"{conclusion}-page-{page}.json", raw)
            data = json.loads(raw)
            runs = data.get("workflow_runs", [])
            if not isinstance(runs, list):
                raise ValueError("Invalid GitHub API response")
            for run in runs:
                if run.get("conclusion") != conclusion or not all(run.get(k) for k in ("id", "name", "created_at", "head_sha", "html_url", "workflow_id")):
                    raise ValueError("Invalid or incomplete run provenance")
                all_runs.append(run)
            if not runs:
                break
    failures = [r for r in all_runs if r["conclusion"] == "failure"]
    successes = [r for r in all_runs if r["conclusion"] == "success"]
    # Match only within the SAME workflow and event to avoid comparing different schedules.
    matched = []
    for fail in failures:
        pool = [s for s in successes if (s["workflow_id"], s.get("event")) == (fail["workflow_id"], fail.get("event"))]
        if not pool:
            continue
        # deterministic, no outcome-driven timing optimization
        success = min(pool, key=lambda s: (abs((__import__("datetime").datetime.fromisoformat(s["created_at"].replace("Z","+00:00")) - __import__("datetime").datetime.fromisoformat(fail["created_at"].replace("Z","+00:00"))).total_seconds()), s["id"]))
        matched.append({"failure_id": fail["id"], "success_id": success["id"], "workflow_id": fail["workflow_id"], "event": fail.get("event"), "failure_url": fail["html_url"], "success_url": success["html_url"]})
    receipt = {"schema": "janus.roosters.real_negative_controls/1.0", "status": "INCONCLUSIVE", "independent_review": "PENDING", "comparison_type": "same_workflow_same_event_nearest_time", "matched_pairs": matched, "failure_count": len(failures), "success_count": len(successes), "r8_admission": "HOLD", "model_training": False, "juxtapose_activation": False, "juxtapose_frozen_cases_role": "DEVELOPMENT_REGRESSION_ONLY_NOT_TEMPORAL_NEGATIVE_CONTROLS", "limitations": ["Observational matching does not establish causality", "No sealed independent exam", "Workflow schedule and commit effects may confound timing"]}
    write_immutable(OUT / "matched_controls.json", (json.dumps(receipt, indent=2) + "\n").encode())
    if not matched:
        print("NO_MATCHED_REAL_FAILURE_CONTROLS: INCONCLUSIVE")
    else:
        print(f"REAL_MATCHED_PAIRS={len(matched)}; SCIENTIFIC_ATTESTATION_PENDING")


if __name__ == "__main__":
    main()
