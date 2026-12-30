"""Validate an existing NIMB proposal. Never publish it or grant authority."""
import json
import os
from pathlib import Path
import subprocess
import sys

from tools import nimb_review_staging as n

LANE = "native-reflection"


def check(rc, output, base, tree, run, attempt):
    prefix = "NIMB_REVIEW_RECEIPT "
    rows = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
    if rc != 3 or len(rows) != 1:
        raise ValueError("NIMB_STAGE_OR_RECEIPT")
    record = json.loads(rows[0])
    proposal = record["proposal_sha"]
    if (not n.SHA.fullmatch(proposal) or record != dict(
            status="HOLD_PENDING_REVIEW", run=run, attempt=attempt, lane=LANE,
            source_sha=base, proposal_sha=proposal, tree_sha=tree,
            ref=f"refs/heads/janus/nimb-review/{LANE}/{run}-{attempt}",
            main_admitted=False, promotion_authority=False)
            or record["main_admitted"] is not False or record["promotion_authority"] is not False):
        raise ValueError("NIMB_HOLD_BINDING")
    return record


def main():
    base, candidate = sys.argv[1:]
    run, attempt = os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    tree = n.validate_candidate(LANE, base, candidate, run, attempt)
    proc = subprocess.run([sys.executable, "-m", "tools.nimb_review_staging",
                           LANE, base, candidate], stdout=subprocess.PIPE, text=True, timeout=360)
    print(proc.stdout, end="")
    record = check(proc.returncode, proc.stdout, base, tree, run, attempt)
    if (n.remote_head(record["ref"]) != record["proposal_sha"] or
            n.validate_candidate(LANE, base, record["proposal_sha"], run, attempt) != tree):
        raise ValueError("NIMB_STAGED_REF_DRIFT")
    with Path("runtime/native-reflection-hold.json").open("x") as dst:
        json.dump(record, dst, sort_keys=True)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as dst:
        print("Native reflection HOLD_PENDING_REVIEW. Main readback pending.", file=dst)


if __name__ == "__main__":
    main()
