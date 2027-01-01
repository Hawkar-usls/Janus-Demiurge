"""Fail-closed independent CI attestation for data-only NIMB proposals.

This verifier is NOT merge/promotion authority. Run only from trusted main.
"""
import json
import os
import re
import sys
from tools import nimb_review_admission as admission

REQUIRED = {
    "hereditary-contract": ("github-actions", 15368),
    "verify": ("github-actions", 15368),
    "secret-persistence-guard": ("github-actions", 15368),
    "GitGuardian Security Checks": ("gitguardian", 46505),
}

WORKFLOWS = {
    "hereditary-contract": (".github/workflows/hereditary-contract.yml", 463155041),
    "verify": (".github/workflows/janus-self-evolution-v2-ci.yml", 355378254),
    "secret-persistence-guard": (".github/workflows/janus-secret-persistence-guard.yml", 349525038),
}

def workflow_evidence(pr, checks, main, api, pages):
    """Bind the Actions app checks to repository-owned runs/jobs and exact PR base.
    A similarly named job from a different workflow is not evidence.
    """
    result = {}
    for check in checks:
        name = check.get("name")
        if name not in WORKFLOWS:
            continue
        match = re.fullmatch(
            r"https://github\.com/" + re.escape(admission.n.REPO)
            + r"/actions/runs/([1-9][0-9]{0,19})/job/([1-9][0-9]{0,19})",
            check.get("details_url") or "")
        admission.need(match is not None, "AUTOMATED_CHECK_RUN_URL")
        run_id, job_id = match.groups()
        admission.need(str(check.get("id")) == job_id, "AUTOMATED_CHECK_JOB_ID")
        run = api("actions/runs/" + run_id)
        path, workflow_id = WORKFLOWS[name]
        admission.need(str(run.get("id")) == run_id
                       and run.get("path") == path
                       and run.get("workflow_id") == workflow_id
                       and run.get("event") == "pull_request"
                       and run.get("head_sha") == pr["head"]["sha"]
                       and run.get("head_branch") == pr["head"]["ref"]
                       and run.get("status") == "completed"
                       and run.get("conclusion") == "success"
                       and (run.get("repository") or {}).get("full_name") == admission.n.REPO
                       and (run.get("head_repository") or {}).get("full_name") == admission.n.REPO,
                       "AUTOMATED_WORKFLOW_IDENTITY")
        attempt = str(run.get("run_attempt", ""))
        admission.need(admission.n.ID.fullmatch(attempt), "AUTOMATED_WORKFLOW_ATTEMPT")
        associated = [p for p in run.get("pull_requests", [])
                      if p.get("number") == pr["number"]
                      and (p.get("base") or {}).get("ref") == "main"
                      and (p.get("base") or {}).get("sha") == main
                      and (p.get("head") or {}).get("ref") == pr["head"]["ref"]
                      and (p.get("head") or {}).get("sha") == pr["head"]["sha"]]
        admission.need(len(associated) == 1, "AUTOMATED_WORKFLOW_PR_BASE")
        jobs = pages(f"actions/runs/{run_id}/attempts/{attempt}/jobs", "jobs")
        matches = [j for j in jobs if str(j.get("id")) == job_id]
        admission.need(len(matches) == 1, "AUTOMATED_WORKFLOW_JOB_MISSING")
        job = matches[0]
        admission.need(str(job.get("run_id")) == run_id
                       and str(job.get("run_attempt")) == attempt
                       and job.get("name") == name
                       and job.get("head_sha") == pr["head"]["sha"]
                       and job.get("status") == "completed"
                       and job.get("conclusion") == "success"
                       and job.get("check_run_url") ==
                           f"https://api.github.com/repos/{admission.n.REPO}/check-runs/{job_id}",
                       "AUTOMATED_WORKFLOW_JOB_IDENTITY")
        result[name] = {"run": run_id, "attempt": attempt, "job": job_id,
                        "workflow_id": workflow_id}
    admission.need(set(result) == set(WORKFLOWS), "AUTOMATED_WORKFLOW_MISSING")
    return result

def review_veto(reviews):
    last = {}
    for review in sorted(reviews, key=lambda x: x.get("id", 0)):
        user = review.get("user") or {}
        login = user.get("login", "").lower()
        if login and user.get("type") == "User" and review.get("state") in (
                "APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
            last[login] = review["state"]
    admission.need("CHANGES_REQUESTED" not in last.values(), "AUTOMATED_REVIEW_VETO")

def check_attestation(pr, checks, main, *, source_verified=False):
    """No authority unless the exact source receipt was independently verified."""
    head = pr["head"]["sha"]
    ref = pr["head"]["ref"]
    original, lane, run, attempt, transport = admission.review_identity(ref)
    admission.need(lane == "research-spine" and not transport, "AUTOMATED_LANE_DENIED")
    admission.need(pr["state"] == "open" and pr["base"]["ref"] == "main"
                   and pr["base"]["sha"] == main
                   and pr["base"]["repo"]["full_name"] == admission.n.REPO
                   and pr["head"]["repo"]["full_name"] == admission.n.REPO,
                   "AUTOMATED_PR_IDENTITY")
    admission.need(pr.get("draft") is False, "AUTOMATED_DRAFT_HOLD")
    admission.need(source_verified, "AUTOMATED_SOURCE_UNVERIFIED")
    admission.need(admission.n.SHA.fullmatch(main) and admission.n.SHA.fullmatch(head),
                   "AUTOMATED_SHA")
    seen = {}
    for check in checks:
        name = check.get("name")
        if name not in REQUIRED:
            continue
        app = check.get("app") or {}
        admission.need(check.get("head_sha") == head
                       and (app.get("slug"), app.get("id")) == REQUIRED[name]
                       and check.get("status") == "completed"
                       and check.get("conclusion") == "success",
                       "AUTOMATED_CHECK_INVALID")
        admission.need(name not in seen, "AUTOMATED_CHECK_AMBIGUOUS")
        seen[name] = check
    admission.need(set(seen) == set(REQUIRED), "AUTOMATED_CHECK_MISSING")
    return {"status": "INDEPENDENT_CI_ATTESTED_NO_MERGE_AUTHORITY",
            "pr": pr["number"], "head_sha": head, "base_sha": main,
            "source_run": run, "source_attempt": attempt,
            "main_admitted": False, "promotion_authority": False}

def publication_decision(pr, attestation, *, current_main, current_head,
                         protected_merge_allowed, source_verified=False):
    """Separate pre-merge authorization; never merges or promotes.

    The caller must obtain protected_merge_allowed from the trusted GitHub
    branch-rules API, not from a PR body or untrusted check.
    """
    admission.need(source_verified, "PUBLICATION_SOURCE_UNVERIFIED")
    admission.need(attestation.get("status") == "INDEPENDENT_CI_ATTESTED_NO_MERGE_AUTHORITY",
                   "PUBLICATION_ATTESTATION")
    admission.need(attestation.get("pr") == pr["number"]
                   and attestation.get("head_sha") == pr["head"]["sha"]
                   and attestation.get("base_sha") == current_main
                   and current_head == pr["head"]["sha"],
                   "PUBLICATION_IDENTITY_MOVED")
    admission.need(pr["state"] == "open" and not pr.get("draft"),
                   "PUBLICATION_PR_HOLD")
    admission.need(protected_merge_allowed is True, "PUBLICATION_PROTECTION_HOLD")
    original, lane, run, attempt, transport = admission.review_identity(pr["head"]["ref"])
    admission.need(lane == "research-spine" and not transport
                   and attestation.get("source_run") == run
                   and attestation.get("source_attempt") == attempt,
                   "PUBLICATION_LANE_OR_RECEIPT")
    admission.need(attestation.get("main_admitted") is False
                   and attestation.get("promotion_authority") is False,
                   "PUBLICATION_AUTHORITY_ESCALATION")
    return {"status": "PREMERGE_SCOPE_AUTHORIZED_NO_MERGE",
            "pr": pr["number"], "head_sha": current_head,
            "base_sha": current_main, "merge_performed": False,
            "main_admitted": False, "promotion_authority": False}

def cli():
    admission.need(os.environ.get("GITHUB_REPOSITORY") == admission.n.REPO
                   and os.environ.get("GITHUB_REF") == "refs/heads/main"
                   and os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch",
                   "AUTOMATED_TRUSTED_MAIN_ONLY")
    admission.need(len(sys.argv) == 2, "AUTOMATED_PR_NUMBER")
    number = sys.argv[1]
    admission.need(admission.n.ID.fullmatch(number), "AUTOMATED_PR_NUMBER")
    main = admission.current_main()
    # Pin the verifier to the trusted event commit, not a moving checkout.
    admission.need(os.environ.get("GITHUB_SHA") == main
                   and admission.n.out("rev-parse", "HEAD") == main,
                   "AUTOMATED_VERIFIER_MOVED")
    pr = admission.api("pulls/" + number)
    head = pr["head"]["sha"]
    checks = admission.pages("commits/" + head + "/check-runs", "check_runs")
    admission.verify(number, False, dispatch=False, expected_head=head)
    record = check_attestation(pr, checks, main, source_verified=True)
    record["workflow_evidence"] = workflow_evidence(
        pr, checks, main, admission.api, admission.pages)
    record["verifier_sha"] = main
    review_veto(admission.pages("pulls/" + number + "/reviews"))
    # Shared autonomous gate is fail-closed: a trusted CI attestation is
    # evidence of CI only, never a surrogate SURVIVE/MAAT or training PASS.
    from tools.janus_autonomous_cycle_gate import decide
    cycle = decide(
        producer_sha=head, verifier_sha=main,
        source_sha=main, current_source_sha=admission.current_main(),
        checks={"sha256": True, "replay_guard": True},
        trusted_verifier=True, source_receipt_verified=True,
        already_executed=False, publication_only=True,
    )
    admission.need(cycle.status == "HOLD" and cycle.reason == "EXAM_NOT_PASS",
                   "AUTONOMOUS_EXAM_UNEXPECTED_AUTHORITY")
    latest = admission.api("pulls/" + number)
    latest_checks = admission.pages("commits/" + head + "/check-runs", "check_runs")
    admission.need(admission.current_main() == main
                   and check_attestation(latest, latest_checks, main, source_verified=True)
                       == {k: v for k, v in record.items()
                           if k not in ("workflow_evidence", "verifier_sha")}
                   and workflow_evidence(latest, latest_checks, main, admission.api,
                                         admission.pages) == record["workflow_evidence"],
                   "AUTOMATED_IDENTITY_MOVED")
    review_veto(admission.pages("pulls/" + number + "/reviews"))
    admission.need(admission.current_main() == main, "AUTOMATED_MAIN_MOVED")
    print("NIMB_SOLO_CI_ATTESTATION " + json.dumps(record, sort_keys=True))
    # No merge or authority. A separate protected merge gate must be developed and tested.
if __name__ == "__main__":
    cli()
