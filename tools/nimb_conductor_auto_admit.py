"""Protected, CI-gated publication of conductor evidence, never model promotion."""
import json
import os
import re
import sys
import time
from urllib.parse import quote

from tools import nimb_review_admission as a
from tools.nimb_solo_ci_attestation import review_veto
from tools import janus_trump_research_admission as pr_ci

CONDUCTOR_REF = re.compile(r"janus/nimb-(?:review|transport)/conductor/[1-9][0-9]{0,19}-[1-9][0-9]{0,19}\Z")


def ci_base(head, transport):
    """The carrier's second parent is the exact canonical base of its CI.
    Payload/ancestry custody is independently checked by a.verify.
    """
    parents = a.n.out("rev-list", "--parents", "-n", "1", head).split()
    a.need(len(parents) == (3 if transport else 2) and parents[0] == head
           and all(a.n.SHA.fullmatch(p) for p in parents)
           and len(set(parents)) == len(parents), "CONDUCTOR_CI_PARENT")
    return parents[-1]


def checkout_test_merge(log, number):
    """Recover GitHub's exact pre-test PR checkout, never arbitrary test output."""
    a.need(a.n.ID.fullmatch(number), "CONDUCTOR_CI_LOG_PR")
    lines = []
    for raw in log.splitlines():
        raw = a.ANSI.sub("", raw).lstrip("\ufeff")
        match = re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z (.*)", raw)
        if match:
            lines.append(match[1])
    starts = [i for i, line in enumerate(lines) if line == "##[group]Run actions/checkout@v4"]
    stops = [i for i, line in enumerate(lines) if line == "##[group]Run actions/setup-python@v5"]
    a.need(len(starts) == len(stops) == 1 and starts[0] < stops[0], "CONDUCTOR_CI_LOG_SCOPE")
    checkout = lines[starts[0]:stops[0]]
    ref = f"refs/remotes/pull/{number}/merge"
    prefix = "[command]/usr/bin/git -c protocol.version=2 fetch --no-tags --prune --no-recurse-submodules --depth=1 origin +"
    pattern = re.compile(re.escape(prefix) + r"([0-9a-f]{40}):" + re.escape(ref))
    fetch = [(i, match[1]) for i, line in enumerate(checkout) if (match := pattern.fullmatch(line))]
    switched = [i for i, line in enumerate(checkout)
                if line == "[command]/usr/bin/git checkout --progress --force " + ref]
    hashes = [i for i, line in enumerate(checkout)
              if line == "[command]/usr/bin/git log -1 --format=%H"]
    a.need(len(fetch) == len(switched) == len(hashes) == 1
           and fetch[0][0] < switched[0] < hashes[0] < len(checkout) - 1
           and checkout[hashes[0] + 1] == fetch[0][1], "CONDUCTOR_CI_LOG_CHECKOUT")
    return fetch[0][1]


def closed_ci_checkout(pr, data, job, run_id, attempt, base):
    """After a protected squash only, GitHub may erase the live PR links.

    Recover the actual immutable test-merge from the official completed job's
    checkout log, not an untrusted receipt or guessed association. The open PR
    admission still requires the exact live association; nonempty mismatches,
    missing logs/objects, and any differing parents/tree fail closed.
    """
    head = pr["head"]["sha"]
    number = str(pr["number"])
    merged = pr.get("merge_commit_sha", "")
    a.need(pr.get("state") == "closed" and pr.get("merged") is True
           and isinstance(pr.get("merged_at"), str)
           and a.n.ID.fullmatch(number) and a.n.SHA.fullmatch(merged)
           and pr.get("base", {}).get("sha") == base
           and pr.get("base", {}).get("ref") == "main"
           and (pr.get("base", {}).get("repo") or {}).get("full_name") == a.n.REPO
           and (pr.get("head", {}).get("repo") or {}).get("full_name") == a.n.REPO
           and data.get("pull_requests") == []
           and data.get("workflow_id") == pr_ci.CI_WORKFLOW_ID
           and data.get("path") == pr_ci.CI_WORKFLOW_PATH,
           "CONDUCTOR_CI_CLOSED_SCOPE")
    jobs = a.pages(f"actions/runs/{run_id}/attempts/{attempt}/jobs", "jobs")
    matches = [x for x in jobs if x.get("name") == "hereditary-contract"]
    a.need(len(matches) == 1 and str(matches[0].get("id")) == str(job.get("id"))
           and isinstance(job.get("completed_at"), str)
           and job["completed_at"] <= pr["merged_at"]
           and any(x.get("name") == "Run actions/checkout@v4"
                   and x.get("status") == "completed" and x.get("conclusion") == "success"
                   for x in job.get("steps", [])), "CONDUCTOR_CI_CLOSED_JOB")
    tested = checkout_test_merge(a.job_log(str(job["id"])), number)
    test_commit = a.api("git/commits/" + tested)
    head_commit = a.api("git/commits/" + head)
    merge_commit = a.api("git/commits/" + merged)
    tree = (head_commit.get("tree") or {}).get("sha", "")
    a.need(a.n.SHA.fullmatch(tree)
           and test_commit.get("sha") == tested
           and head_commit.get("sha") == head and merge_commit.get("sha") == merged
           and [x.get("sha") for x in test_commit.get("parents", [])] == [base, head]
           and [x.get("sha") for x in merge_commit.get("parents", [])] == [base]
           and (test_commit.get("tree") or {}).get("sha") == tree
           and (merge_commit.get("tree") or {}).get("sha") == tree
           and a.api("branches/main").get("protected") is True
           and a.ancestor(merged, a.current_main()), "CONDUCTOR_CI_CLOSED_TREE")
    print("NIMB_CONDUCTOR_CI_CLOSED_CHECKOUT_VERIFIED", number, run_id, attempt,
          tested, base, head, merged, flush=True)


def verified_ci(pr):
    head = pr["head"]["sha"]
    ref = pr["head"]["ref"]
    _, lane, _, _, transport = a.review_identity(ref)
    a.need(lane == "conductor", "CONDUCTOR_CI_LANE")
    checks = a.pages("commits/" + head + "/check-runs?check_name=hereditary-contract",
                     "check_runs")
    matches = [c for c in checks if c.get("name") == "hereditary-contract"
               and c.get("head_sha") == head
               and (c.get("app") or {}).get("id") == 15368]
    a.need(bool(matches), "CONDUCTOR_CI_MISSING")
    check = max(matches, key=lambda c: c.get("id", 0))
    a.need(check.get("status") == "completed" and check.get("conclusion") == "success",
           "CONDUCTOR_CI_FAILED")
    url = check.get("details_url") or ""
    match = re.fullmatch(
        r"https://github\.com/" + re.escape(a.n.REPO)
        + r"/actions/runs/([1-9][0-9]{0,19})/job/([1-9][0-9]{0,19})", url)
    a.need(match is not None, "CONDUCTOR_CI_URL")
    run_id, job_id = match.groups()
    a.need(str(check.get("id")) == job_id, "CONDUCTOR_CI_CHECK_ID")
    run = a.api("actions/runs/" + run_id)
    event = run.get("event")
    a.need(event == "pull_request", "CONDUCTOR_CI_EVENT")
    attempt = str(run.get("run_attempt", ""))
    data = a.ci_run(run_id, attempt, event)
    a.need(data.get("head_sha") == head and data.get("head_branch") == ref,
           "CONDUCTOR_CI_BINDING")
    # Verify the exact PR-linked CI base, including immutable two-parent carriers.
    base = ci_base(head, transport)
    # The original strict live PR association is mandatory before publication.
    # Only a previously merged conductor PR whose live links vanished can use
    # official checkout custody as independent post-merge evidence.
    closed_recovery = (pr.get("state") == "closed" and pr.get("merged") is True
                       and data.get("pull_requests") == [])
    if not closed_recovery:
        pr_ci.verify_ci_run(run_id, attempt, ref, head, str(pr["number"]), base)
    job = a.api("actions/jobs/" + job_id)
    a.need(str(job.get("id")) == job_id and str(job.get("run_id")) == run_id
           and str(job.get("run_attempt")) == attempt
           and job.get("name") == "hereditary-contract"
           and job.get("head_sha") == head and job.get("status") == "completed"
           and job.get("conclusion") == "success", "CONDUCTOR_CI_JOB")
    if closed_recovery:
        closed_ci_checkout(pr, data, job, run_id, attempt, base)
    return run_id, attempt


def admit(run_id, attempt):
    a.need(os.environ.get("GITHUB_REPOSITORY") == a.n.REPO
           and os.environ.get("GITHUB_REF") == "refs/heads/main"
           and os.environ.get("GITHUB_EVENT_NAME") in ("workflow_run", "workflow_dispatch")
           and os.environ.get("GITHUB_RUN_ATTEMPT") == "1", "CONDUCTOR_AUTO_SCOPE")
    main = a.current_main()
    a.need(a.n.out("rev-parse", "HEAD") == main
           and os.environ.get("GITHUB_SHA") == main, "CONDUCTOR_AUTO_VERIFIER_MOVED")
    run = a.api("actions/runs/" + run_id)
    event = run.get("event")
    a.need(event == "pull_request", "CONDUCTOR_CI_EVENT")
    data = a.ci_run(run_id, attempt, event)
    ref, head = data["head_branch"], data["head_sha"]
    _, lane, _, _, transport = a.review_identity(ref)
    a.need(lane == "conductor", "CONDUCTOR_CI_LANE")
    prs = a.pages("pulls?state=open&head=" + quote("Hawkar-usls:" + ref, safe="")
                  + "&base=main")
    matches = [p for p in prs if (p.get("head") or {}).get("sha") == head]
    if not matches:
        print("NIMB_CONDUCTOR_NO_CURRENT_PROPOSAL", run_id, flush=True)
        return
    a.need(len(matches) == 1, "CONDUCTOR_PR_AMBIGUOUS")
    number = str(matches[0]["number"])
    pr = a.api("pulls/" + number)
    a.need(pr.get("state") == "open" and pr.get("draft") is False
           and pr.get("mergeable") is True and pr.get("mergeable_state") == "clean"
           and pr.get("base", {}).get("sha") == main
           and pr.get("head", {}).get("sha") == head, "CONDUCTOR_PR_NOT_CLEAN")
    a.need(ci_base(head, transport) == main, "CONDUCTOR_SOURCE_NOT_CURRENT_MAIN")
    a.need((a.api("branches/main").get("protected") is True), "CONDUCTOR_UNPROTECTED_MAIN")
    a.need(verified_ci(pr) == (run_id, attempt), "CONDUCTOR_CI_SUPERSEDED")
    review_veto(a.pages("pulls/" + number + "/reviews"))
    a.verify(number, False, dispatch=False, expected_head=head)
    latest = a.api("pulls/" + number)
    a.need(a.current_main() == main and latest.get("state") == "open"
           and latest.get("head", {}).get("sha") == head
           and latest.get("base", {}).get("sha") == main
           and latest.get("mergeable") is True and latest.get("mergeable_state") == "clean",
           "CONDUCTOR_PR_MOVED")
    review_veto(a.pages("pulls/" + number + "/reviews"))
    result = json.loads(a.gh("-X", "PUT", "repos/" + a.n.REPO + "/pulls/" + number + "/merge",
                             "-f", "sha=" + head, "-f", "merge_method=squash"))
    a.need(result.get("merged") is True and a.n.SHA.fullmatch(result.get("sha", "")),
           "CONDUCTOR_MERGE_UNCONFIRMED")
    a.verify(number, True, dispatch=False, expected_head=head, expected_merge=result["sha"])
    print("NIMB_CONDUCTOR_AUTO_ADMITTED", number, head, result["sha"],
          "promotion_authority=false", flush=True)


def process_source(run_id, attempt, recovery_pr=None):
    """Open direct source, or explicitly recover a pre-existing exact carrier.
    No new carrier, rewrite, duplicate computation, or automatic stale selection.
    """
    event = os.environ.get("GITHUB_EVENT_NAME")
    a.need(os.environ.get("GITHUB_REPOSITORY") == a.n.REPO
           and os.environ.get("GITHUB_REF") == "refs/heads/main"
           and ((event == "workflow_run" and recovery_pr is None)
                or (event == "workflow_dispatch" and isinstance(recovery_pr, str)
                    and a.n.ID.fullmatch(recovery_pr)))
           and os.environ.get("GITHUB_RUN_ATTEMPT") == "1"
           and a.n.ID.fullmatch(run_id) and attempt == "1", "CONDUCTOR_AUTO_SCOPE")
    main = a.current_main()
    a.need(a.n.out("rev-parse", "HEAD") == main
           and os.environ.get("GITHUB_SHA") == main, "CONDUCTOR_AUTO_VERIFIER_MOVED")
    source = a.source_run(run_id, attempt, main)
    a.need(source.get("path") == ".github/workflows/janus-demiurge-conductor.yml",
           "CONDUCTOR_SOURCE_WORKFLOW")
    rows = a.receipts(run_id, attempt, main, staged_only=True)
    if not rows:
        print("NIMB_CONDUCTOR_NO_STAGED_EVIDENCE", run_id, flush=True)
        return
    ref = f"janus/nimb-review/conductor/{run_id}-{attempt}"
    a.need(set(rows) == {ref}, "CONDUCTOR_SOURCE_SCOPE")
    row = rows[ref]
    if recovery_pr is None:
        a.need(row["source_sha"] == main, "CONDUCTOR_SOURCE_NOT_CURRENT_MAIN")
        pr = a.propose_one(ref, row, main)
        if pr is None:
            print("NIMB_CONDUCTOR_NO_OPEN_PROPOSAL", run_id, flush=True)
            return
        head = row["proposal_sha"]
    else:
        pr = a.api("pulls/" + recovery_pr)
        selected = pr.get("head") or {}
        original, lane, source_run, source_attempt, transport = a.review_identity(selected.get("ref", ""))
        a.need(original == ref and lane == "conductor" and source_run == run_id
               and source_attempt == attempt and str(pr.get("number")) == recovery_pr
               and pr.get("state") == "open" and pr.get("draft") is False
               and pr.get("base", {}).get("sha") == main
               and a.n.SHA.fullmatch(selected.get("sha", ""))
               and (transport or row["source_sha"] == main), "CONDUCTOR_RECOVERY_PR")
        head, ref = selected["sha"], selected["ref"]
    number = str(pr["number"])
    a.verify(number, False, dispatch=False, expected_head=head)
    if recovery_pr is not None:
        a.need(ci_base(head, transport) == main, "CONDUCTOR_SOURCE_NOT_CURRENT_MAIN")
    a.need(a.current_main() == main, "CONDUCTOR_AUTO_VERIFIER_MOVED")
    # Wait briefly for the PR-linked run, not a workflow_dispatch substitute.
    endpoint = (f"actions/workflows/{pr_ci.CI_WORKFLOW_ID}/runs?"
                f"branch={quote(ref, safe='')}&event=pull_request")
    for _ in range(12):
        candidates = [r for r in a.pages(endpoint, "workflow_runs")
                      if r.get("head_sha") == head and r.get("head_branch") == ref
                      and r.get("event") == "pull_request"]
        a.need(len(candidates) <= 1, "CONDUCTOR_CI_AMBIGUOUS")
        if candidates:
            break
        time.sleep(5)
    else:
        a.need(False, "CONDUCTOR_PR_CI_NOT_CREATED")
    ci_run, ci_attempt = pr_ci.request_pr_contract_ci(
        ref, head, number, main, branch_pattern=CONDUCTOR_REF)
    admit(ci_run, ci_attempt)


if __name__ == "__main__":
    a.need(len(sys.argv) in (3, 4), "CONDUCTOR_SOURCE_ARGUMENTS")
    process_source(*sys.argv[1:])
