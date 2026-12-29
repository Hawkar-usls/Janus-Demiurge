"""Fetch authentic GitHub Actions run JSON without mutating GitHub or existing files.

Requires network access to api.github.com. Uses GitHub REST API responses verbatim,
with no fabricated events. Outputs immutable raw response and SHA256 sidecar.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="Hawkar-usls/Janus-Demiurge")
    p.add_argument("--run-id", type=int, action="append", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if a.repo != "Hawkar-usls/Janus-Demiurge":
        p.error("repository must be the canonical JANUS repository")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("GITHUB_TOKEN")
    for run_id in a.run_id:
        target = a.output_dir / f"run-{run_id}.json"
        digest_path = a.output_dir / f"run-{run_id}.sha256"
        if target.exists() or digest_path.exists():
            p.error(f"refusing to overwrite evidence: {run_id}")
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "JANUS-ROOSTERS-readonly"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        url = f"https://api.github.com/repos/{a.repo}/actions/runs/{run_id}"
        with urlopen(Request(url, headers=headers), timeout=25) as response:
            raw = response.read()
        record = json.loads(raw)
        if (record.get("id") != run_id or not record.get("created_at") or
                not record.get("head_sha") or not record.get("html_url")):
            raise ValueError(f"incomplete or mismatched real run: {run_id}")
        target.write_bytes(raw)
        digest_path.write_text(hashlib.sha256(raw).hexdigest() + "  " + target.name + "\n", encoding="ascii")
        print(json.dumps({"run_id": run_id, "sha256": hashlib.sha256(raw).hexdigest(), "path": str(target)}))


if __name__ == "__main__":
    main()
