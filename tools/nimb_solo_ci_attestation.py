"""Fail-closed independent CI attestation for data-only NIMB proposals.

This verifier is NOT merge/promotion authority. Run only from trusted main.
"""
import json
import os
import sys
from tools import nimb_review_admission as admission

REQUIRED = {
    "hereditary-contract": ("github-actions", 15368),
    "verify": ("github-actions", 15368),
    "secret-persistence-guard": ("github-actions", 15368),
    "GitGuardian Security Checks": ("gitguardian", 46505),
}

def check_attestation(pr, checks, main, *, source_verified=False):
    """No authority unless the exact source receipt was independently verified."""
    head = pr["head"]["sha"]
    ref = pr["head"]["ref"]
    original, lane, run, attempt, transport = admission.review_identity(ref)
    admission.need(lane == "research-spine" and not transport, "AUTOMATED_LANE_DENIED")
    admission.need(pr["state"] == "open" and pr["base"]["ref"] == "main"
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
    number = sys.argv[1]
    admission.need(admission.n.ID.fullmatch(number), "AUTOMATED_PR_NUMBER")
    main = admission.current_main()
    # Exact source/run/path/tree verification from trusted main, before CI attestation.
    admission.verify(number, False, dispatch=False)
    pr = admission.api("pulls/" + number)
    checks = admission.pages("commits/" + pr["head"]["sha"] + "/check-runs", "check_runs")
    record = check_attestation(pr, checks, main, source_verified=True)
    admission.need(admission.current_main() == main
                   and admission.api("pulls/" + number)["head"]["sha"] == record["head_sha"],
                   "AUTOMATED_IDENTITY_MOVED")
    print("NIMB_SOLO_CI_ATTESTATION " + json.dumps(record, sort_keys=True))
    # No merge or authority. A separate protected merge gate must be developed and tested.
if __name__ == "__main__":
    cli()
