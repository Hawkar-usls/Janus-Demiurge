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

CONDUCTOR_REF = re.compile(r"janus/nimb-review/conductor/[1-9][0-9]{0,19}-[1-9][0-9]{0,19}\Z")


def verified_ci(pr):
    head = pr["head"]["sha"]
    ref = pr["head"]["ref"]
    _, lane, _, _, transport = a.review_identity(ref)
    a.need(lane == "conductor" and not transport, "CONDUCTOR_CI_LANE")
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
    # CI is bound to the original direct producer parent, even after merge.
    parents = a.n.out("rev-list", "--parents", "-n", "1", head).split()
    a.need(len(parents) == 2 and parents[0] == head, "CONDUCTOR_CI_PARENT")
    pr_ci.verify_ci_run(run_id, attempt, ref, head, str(pr["number"]), parents[1])
    job = a.api("actions/jobs/" + job_id)
    a.need(str(job.get("id")) == job_id and str(job.get("run_id")) == run_id
           and str(job.get("run_attempt")) == attempt
           and job.get("name") == "hereditary-contract"
           and job.get("head_sha") == head and job.get("status") == "completed"
           and job.get("conclusion") == "success", "CONDUCTOR_CI_JOB")
    return run_id, attempt


def admit(run_id, attempt):
    a.need(os.environ.get("GITHUB_REPOSITORY") == a.n.REPO
           and os.environ.get("GITHUB_REF") == "refs/heads/main"
           and os.environ.get("GITHUB_EVENT_NAME") == "workflow_run"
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
    a.need(lane == "conductor" and not transport, "CONDUCTOR_CI_LANE")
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
    a.need(a.n.out("rev-list", "--parents", "-n", "1", head).split() == [head, main],
           "CONDUCTOR_SOURCE_NOT_CURRENT_MAIN")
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


def process_source(run_id, attempt):
    """Open/recover the exact source PR, wait for its PR check, and admit inline."""
    a.need(os.environ.get("GITHUB_REPOSITORY") == a.n.REPO
           and os.environ.get("GITHUB_REF") == "refs/heads/main"
           and os.environ.get("GITHUB_EVENT_NAME") == "workflow_run"
           and os.environ.get("GITHUB_RUN_ATTEMPT") == "1"
           and attempt == "1", "CONDUCTOR_AUTO_SCOPE")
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
    a.need(row["source_sha"] == main, "CONDUCTOR_SOURCE_NOT_CURRENT_MAIN")
    pr = a.propose_one(ref, row, main)
    if pr is None:
        print("NIMB_CONDUCTOR_NO_OPEN_PROPOSAL", run_id, flush=True)
        return
    number = str(pr["number"])
    head = row["proposal_sha"]
    a.verify(number, False, dispatch=False, expected_head=head)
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
    a.need(len(sys.argv) == 3, "CONDUCTOR_SOURCE_ARGUMENTS")
    process_source(sys.argv[1], sys.argv[2])
