"""Review custody and restart for selected NIMB research lanes.
No update to main, merge, approval, checkpoint promotion or method override.
Only receipt-backed proposals from completed canonical Actions runs qualify.
"""
import argparse
import json
import os
import re
import subprocess
from urllib.parse import quote
from tools import nimb_review_staging as n

PREFIX = "janus/nimb-review/"
BRANCH = re.compile(r"janus/nimb-review/([a-zA-Z0-9_-]+)/([1-9][0-9]{0,19})-([1-9][0-9]{0,19})\Z")
SOURCE = {
    "conductor": "janus-demiurge-conductor.yml",
    "survive-r7-plan": "janus-survive-r7-admission.yml",
    "survive-r8-plan": "janus-survive-r8-admission.yml",
    "survive-comparison": "janus-survive-r6c-mesh.yml",
    "outcome-learning": "janus-outcome-learning.yml",
    "native-r65g": "janus-native-model.yml",
    "native-r65c": "janus-native-model.yml",
    "native-reservation": "janus-native-model.yml",
}
SOURCE.update({lane: "janus-survive-r6c-mesh.yml" for lane in n.SCOPES
               if lane.startswith("survive-worker-")})
ANSI = re.compile(r"\x1b\[[0-9;]*m")
MARKER = re.compile(r"^(?:\S+ )?NIMB_REVIEW_RECEIPT (\{.*\})$")

def need(condition, reason):
    if not condition:
        raise RuntimeError("NIMB_ADMISSION_HOLD:" + reason)

def gh(*args):
    # Never expose source logs, event payloads, or API error bodies.
    result = subprocess.run(["gh", "api", *args], capture_output=True,
                            timeout=90, check=False)
    need(result.returncode == 0, "GITHUB_API")
    need(len(result.stdout) <= 32 * 1024 * 1024, "API_SIZE")
    return result.stdout.decode("utf-8")

def api(path):
    return json.loads(gh("repos/" + n.REPO + "/" + path))

def pages(path, key=None):
    result = []
    for page in range(1, 21):
        suffix = "&" if "?" in path else "?"
        data = api(path + suffix + f"per_page=100&page={page}")
        items = data[key] if key else data
        need(isinstance(items, list), "API_LIST")
        result.extend(items)
        if len(items) < 100:
            return result
    raise RuntimeError("NIMB_ADMISSION_HOLD:PAGINATION_LIMIT")

def identity(ref):
    match = BRANCH.fullmatch(ref)
    need(match is not None, "REF")
    lane, run, attempt = match.groups()
    need(lane in SOURCE and attempt == "1", "LANE_OR_ATTEMPT")
    return lane, run, attempt

def ancestor(a, b):
    return n.git("merge-base", "--is-ancestor", a, b, check=False).returncode == 0

def current_main():
    n.git("fetch", "--no-tags", "origin", "refs/heads/main:refs/remotes/origin/main")
    main = n.out("rev-parse", "refs/remotes/origin/main")
    need(main == n.remote_head("refs/heads/main"), "MAIN_CHANGED")
    return main

def source_run(run, attempt, main):
    data = api("actions/runs/" + run)
    need(str(data.get("id")) == run and str(data.get("run_attempt")) == attempt
         and data.get("status") == "completed" and data.get("head_branch") == "main"
         and data.get("event") in ("push", "schedule", "workflow_dispatch", "workflow_run", "repository_dispatch")
         and (data.get("repository") or {}).get("full_name") == n.REPO
         and (data.get("head_repository") or {}).get("full_name") == n.REPO
         and n.SHA.fullmatch(data.get("head_sha", ""))
         and ancestor(data["head_sha"], main), "SOURCE_RUN")
    return data

def log_records(log):
    for line in log.splitlines():
        match = MARKER.fullmatch(ANSI.sub("", line).strip())
        if match:
            try:
                row = json.loads(match[1])
            except ValueError:
                continue
            if isinstance(row, dict):
                yield row

def receipts(run, attempt, main):
    data = source_run(run, attempt, main)
    path = data.get("path")
    need(path in {".github/workflows/" + x for x in SOURCE.values()}, "SOURCE_WORKFLOW")
    records = {}
    for job in pages(f"actions/runs/{run}/attempts/{attempt}/jobs", "jobs"):
        if job.get("conclusion") not in ("success", "failure"):
            continue
        jid = str(job.get("id", ""))
        need(n.ID.fullmatch(jid), "JOB_ID")
        for row in log_records(gh(f"repos/{n.REPO}/actions/jobs/{jid}/logs")):
            lane = row.get("lane")
            if not isinstance(lane, str) or lane not in SOURCE:
                continue
            need(path == ".github/workflows/" + SOURCE[lane], "RECEIPT_WORKFLOW")
            ref = PREFIX + lane + "/" + run + "-" + attempt
            need(row.get("status") == "HOLD_PENDING_REVIEW"
                 and row.get("ref") == "refs/heads/" + ref
                 and row.get("run") == run and row.get("attempt") == attempt
                 and row.get("main_admitted") is False and row.get("promotion_authority") is False
                 and all(isinstance(row.get(k), str) and n.SHA.fullmatch(row[k])
                         for k in ("source_sha", "proposal_sha", "tree_sha")), "RECEIPT")
            need(ref not in records or records[ref] == row, "CONFLICTING_RECEIPTS")
            records[ref] = row
    return records

def paths(a, b):
    return {p.decode("utf-8") for p in
            n.git("diff", "--name-only", "-z", "--no-renames", a, b).stdout.split(b"\0") if p}

def entry(commit, path):
    return n.git("ls-tree", commit, "--", path).stdout

def validate(row, main):
    lane, run, attempt = identity(row["ref"].removeprefix("refs/heads/"))
    base, head = row["source_sha"], row["proposal_sha"]
    need(ancestor(base, main), "NONCANONICAL_BASE")
    need(n.validate_candidate(lane, base, head, run, attempt) == row["tree_sha"], "TREE")
    changed = paths(base, head)
    # Restrict the automated intake to data objects. Unknown names/types remain
    # durable in staging for separate review; never execute any object here.
    need(all(re.fullmatch(r"[A-Za-z0-9_./-]+", p)
             and p.endswith((".json", ".json.gz", ".pt", ".pt.gz", ".sha256"))
             for p in changed), "DATA_ONLY")
    # R6 admits only a single sealed append-only reservation, never a
    # checkpoint, outcome or mutable native decision.
    if lane == "native-reservation":
        need(len(changed) == 1, "RESERVATION_COUNT")
        from tools.nimb_r65d_continuation import verify_git_reservation
        verify_git_reservation(row, main, next(iter(changed)))
    else:
        need(all(not p.startswith(("janus_model/checkpoints/", "janus_model/state/r65d-native-homeostasis/"))
                 and p != "janus_model/state/JANUS_MODEL_STATE.json" for p in changed), "AUTHORITY_PATH")
    if lane in ("survive-r7-plan", "survive-r8-plan"):
        need(len(changed) == 1, "PLAN_COUNT")
    return changed

def freshness(row, main, changed):
    need(all(entry(row["source_sha"], p) == entry(main, p) for p in changed), "STALE_PATH")

def propose_one(ref, row, main):
    # Do not recreate a closed/rejected PR or issue a duplicate.
    existing = pages("pulls?state=all&head=" + quote("Hawkar-usls:" + ref, safe="") + "&base=main")
    if existing:
        need(len(existing) == 1 and existing[0]["head"]["sha"] == row["proposal_sha"],
             "EXISTING_PR_CONFLICT")
        print("NIMB_REVIEW_ALREADY_EXISTS", ref)
        return
    n.git("fetch", "--no-tags", "origin", "refs/heads/" + ref)
    need(n.out("rev-parse", "FETCH_HEAD") == row["proposal_sha"]
         and n.remote_head("refs/heads/" + ref) == row["proposal_sha"], "REF_CHANGED")
    changed = validate(row, main)
    freshness(row, main, changed)
    need(current_main() == main, "MAIN_CHANGED")
    title = "NIMB review: " + row["lane"] + " " + row["run"]
    body = ("Evidence proposal only. Independent review of exact head is required. "
            "No promotion or training authority.\n\nSource receipt:\n"
            + json.dumps(row, sort_keys=True))
    created = json.loads(gh("-X", "POST", "repos/" + n.REPO + "/pulls",
                            "-f", "title=" + title, "-f", "body=" + body,
                            "-f", "head=" + ref, "-f", "base=main"))
    need(created.get("head", {}).get("sha") == row["proposal_sha"], "PR_HEAD")
    print("NIMB_REVIEW_PR", created["number"], row["proposal_sha"])

def propose(run):
    need(n.ID.fullmatch(run), "RUN_ID")
    main = current_main()
    failures = []
    for ref, row in receipts(run, "1", main).items():
        try:
            propose_one(ref, row, main)
        except (RuntimeError, ValueError, subprocess.TimeoutExpired):
            print("NIMB_PROPOSAL_HOLD", ref)
            failures.append(ref)
    need(not failures, "ONE_OR_MORE_PROPOSALS_HELD")

def approved(pr, reviews):
    # Last decisive review per human, never a bot or the proposal author.
    last = {}
    for review in sorted(reviews, key=lambda x: x.get("id", 0)):
        user = review.get("user") or {}
        login = user.get("login", "").lower()
        if not login or user.get("type") != "User":
            continue
        if review.get("state") in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
            last[login] = review
    author = pr["user"]["login"].lower()
    return (not any(r.get("state") == "CHANGES_REQUESTED" for r in last.values())
            and any(login != author and r.get("state") == "APPROVED"
                    and r.get("commit_id") == pr["head"]["sha"]
                    and r.get("author_association") in ("OWNER", "MEMBER", "COLLABORATOR")
                    for login, r in last.items()))

def merged_readback(row, merged, main, changed):
    need(n.SHA.fullmatch(merged) and ancestor(merged, main), "MERGE_NOT_ON_MAIN")
    parents = n.out("rev-list", "--parents", "-n", "1", merged).split()
    need(len(parents) in (2, 3), "MERGE_PARENTS")
    previous = parents[1]
    need(ancestor(row["source_sha"], previous), "MERGE_BASE")
    freshness(row, previous, changed)
    need(paths(previous, merged) == changed, "MERGE_EXTRA_PATHS")
    need(all(entry(merged, p) == entry(row["proposal_sha"], p) == entry(main, p)
             for p in changed), "MERGE_OR_MAIN_MISMATCH")

def route(lane):
    # Plan pushes already wake Mesh. Conductor pushes wake admissions;
    # native R65G/R65C receipts await the existing scheduled Native gate.
    if lane.startswith("survive-worker-"):
        return "janus-survive-r6c-mesh.yml"
    if lane in ("survive-comparison", "outcome-learning", "native-reservation"):
        return "janus-native-model.yml"
    return None

def verify(number, after_merge, *, dispatch=True):
    need(n.ID.fullmatch(number), "PR_NUMBER")
    main = current_main()
    pr = api("pulls/" + number)
    head = pr["head"]
    ref = head["ref"]
    lane, run, attempt = identity(ref)
    need(pr["base"]["ref"] == "main" and pr["base"]["repo"]["full_name"] == n.REPO
         and head["repo"]["full_name"] == n.REPO, "PR_REPOSITORY")
    row = receipts(run, attempt, main).get(ref)
    need(row and head["sha"] == row["proposal_sha"], "UNATTESTED_HEAD")
    n.git("fetch", "--no-tags", "origin", "refs/pull/" + number + "/head")
    need(n.out("rev-parse", "FETCH_HEAD") == head["sha"], "PR_MOVED")
    changed = validate(row, main)
    if not after_merge:
        need(pr.get("state") == "open", "PR_CLOSED")
        freshness(row, main, changed)
        print("NIMB_REVIEW_SCOPE_PASS", number, head["sha"])
        return
    need(pr.get("merged") is True and pr.get("state") == "closed"
         and approved(pr, pages("pulls/" + number + "/reviews")), "INDEPENDENT_REVIEW")
    merged_readback(row, pr.get("merge_commit_sha") or "", main, changed)
    if not dispatch:
        return row, pr, main
    print("NIMB_REVIEWED_MAIN_READBACK", number, head["sha"], main, "promotion_authority=false")
    target = route(lane)
    if not target:
        print("NIMB_EXISTING_TRIGGER_OR_SCHEDULE", lane)
        return
    # Request a fresh guarded run; it re-evaluates all actual inputs and MAAT.
    # No duplicate on rerun, no retry after ambiguous dispatch, no forced train.
    need(os.environ.get("GITHUB_RUN_ATTEMPT") == "1", "REPLAY")
    active = [r for status in ("queued", "in_progress", "requested", "waiting", "pending")
              for r in pages("actions/workflows/" + target + "/runs?branch=main&status=" + status, "workflow_runs")]
    if active:
        print("NIMB_EXISTING_RUN", target)
        return
    need(current_main() == main, "MAIN_CHANGED")
    args = ["-X", "POST", "repos/" + n.REPO + "/actions/workflows/" + target + "/dispatches",
            "-f", "ref=main"]
    if target == "janus-native-model.yml":
        args += ["-f", "inputs[mode]=train_and_run", "-f", "inputs[force_train]=false"]
    gh(*args)
    print("NIMB_GUARDED_WAKE_REQUESTED", target, "admission_authority=false")

def cli():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("propose", "verify", "resume"))
    p.add_argument("number")
    args = p.parse_args()
    need(os.environ.get("GITHUB_REPOSITORY") == n.REPO
         and os.environ.get("GITHUB_REF") == "refs/heads/main", "SCOPE")
    if args.mode == "propose":
        need(os.environ.get("GITHUB_EVENT_NAME") in ("workflow_run", "workflow_dispatch"), "EVENT")
        propose(args.number)
    else:
        need(os.environ.get("GITHUB_EVENT_NAME") == "pull_request_target", "EVENT")
        verify(args.number, args.mode == "resume")

if __name__ == "__main__":
    cli()
