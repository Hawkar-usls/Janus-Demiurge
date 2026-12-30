"""Separate fail-closed scope publication decision, read-only.

No GitHub write endpoint, no merge, no training, no NIMB policy substitution.
A live policy that is unavailable or permits unproven bypass is a HOLD.
"""
import hashlib
import json
import os
import re
import sys
from tools import nimb_review_admission as a
from tools import nimb_solo_ci_attestation as ci

WORKFLOW_PATH = ".github/workflows/nimb-solo-ci-attestation.yml"
WORKFLOW_ID = 473665538
MARKER = re.compile(r"^(?:\S+ )?NIMB_SOLO_CI_ATTESTATION (\{.*\})$")

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("utf-8")).hexdigest()

def official_attestation(run_id, main, number, api, pages, job_log):
    a.need(a.n.ID.fullmatch(run_id), "PUBLICATION_ATTESTATION_ID")
    run = api("actions/runs/" + run_id)
    a.need(str(run.get("id")) == run_id and run.get("workflow_id") == WORKFLOW_ID
           and run.get("path") == WORKFLOW_PATH and run.get("event") == "workflow_dispatch"
           and run.get("head_branch") == "main" and run.get("head_sha") == main
           and run.get("run_attempt") == 1
           and run.get("status") == "completed" and run.get("conclusion") == "success"
           and (run.get("repository") or {}).get("full_name") == a.n.REPO
           and (run.get("head_repository") or {}).get("full_name") == a.n.REPO,
           "PUBLICATION_ATTESTATION_RUN")
    jobs = pages("actions/runs/" + run_id + "/attempts/1/jobs", "jobs")
    matched = [job for job in jobs if job.get("name") == "trusted-main-attestation"]
    a.need(len(matched) == 1, "PUBLICATION_ATTESTATION_JOB")
    job = matched[0]
    jid = str(job.get("id", ""))
    a.need(a.n.ID.fullmatch(jid) and str(job.get("run_id")) == run_id
           and job.get("run_attempt") == 1 and job.get("head_sha") == main
           and job.get("status") == "completed" and job.get("conclusion") == "success",
           "PUBLICATION_ATTESTATION_JOB")
    rows = []
    for line in job_log(jid).splitlines():
        match = MARKER.fullmatch(a.ANSI.sub("", line))
        if match:
            rows.append(json.loads(match[1]))
    a.need(len(rows) == 1 and isinstance(rows[0], dict), "PUBLICATION_ATTESTATION_MARKER")
    row = rows[0]
    a.need(row.get("pr") == int(number) and row.get("base_sha") == main
           and row.get("verifier_sha") == main
           and row.get("status") == "INDEPENDENT_CI_ATTESTED_NO_MERGE_AUTHORITY"
           and row.get("main_admitted") is False and row.get("promotion_authority") is False,
           "PUBLICATION_ATTESTATION_BINDING")
    return row, jid

def protection_snapshot(api, pages, main):
    """Inspect effective server policy; never infer full rules from UI or partial branch summary."""
    branch = api("branches/main")
    a.need(branch.get("protected") is True
           and (branch.get("commit") or {}).get("sha") == main, "PUBLICATION_BRANCH_MOVED")
    protection = api("branches/main/protection")
    # All active rules must be understood. This R1 handles the observed classic rule only.
    rulesets = pages("rulesets")
    rules = pages("rules/branches/main")
    a.need(rulesets == [] and rules == [], "PUBLICATION_UNSUPPORTED_RULESET")
    required = protection.get("required_status_checks") or {}
    checks = required.get("checks")
    a.need(required.get("strict") is True and isinstance(checks, list)
           and len(checks) == 1 and checks[0].get("context") == "hereditary-contract"
           and checks[0].get("app_id") in (15368,), "PUBLICATION_REQUIRED_CHECKS")
    reviews = protection.get("required_pull_request_reviews")
    a.need(isinstance(reviews, dict) and reviews.get("required_approving_review_count") == 0
           and reviews.get("require_code_owner_reviews") is False
           and reviews.get("require_last_push_approval") is False,
           "PUBLICATION_PR_POLICY")
    # No merge actor is independently bound yet. Require protection for every
    # actor, rather than relying on an administrator to voluntarily avoid override.
    a.need((protection.get("enforce_admins") or {}).get("enabled") is True,
           "PUBLICATION_ADMIN_BYPASS_NOT_EXCLUDED")
    for setting in ("allow_force_pushes", "allow_deletions"):
        a.need((protection.get(setting) or {}).get("enabled") is False,
               "PUBLICATION_UNSAFE_BRANCH_POLICY")
    exemptions = reviews.get("bypass_pull_request_allowances") or {}
    a.need(isinstance(exemptions, dict) and not any(exemptions.values()),
           "PUBLICATION_PR_BYPASS_ALLOWANCES")
    return {"branch": "main", "main_sha": main, "policy_sha256": digest(protection),
            "ruleset_count": 0, "required_check": "hereditary-contract",
            "required_check_app_id": 15368, "strict": True, "enforce_admins": True}

def fresh_attestation(number, main, api, pages):
    pr = api("pulls/" + number)
    a.need(pr.get("mergeable") is True and pr.get("mergeable_state") == "clean",
           "PUBLICATION_PR_NOT_CLEAN")
    head = pr["head"]["sha"]
    a.verify(number, False, dispatch=False, expected_head=head)
    checks = pages("commits/" + head + "/check-runs", "check_runs")
    record = ci.check_attestation(pr, checks, main, source_verified=True)
    record["workflow_evidence"] = ci.workflow_evidence(pr, checks, main, api, pages)
    record["verifier_sha"] = main
    ci.review_veto(pages("pulls/" + number + "/reviews"))
    return pr, record

def make_decision(number, attestation_run, main):
    row, job = official_attestation(attestation_run, main, number, a.api, a.pages, a.job_log)
    first_policy = protection_snapshot(a.api, a.pages, main)
    pr, observed = fresh_attestation(number, main, a.api, a.pages)
    a.need(observed == row, "PUBLICATION_ATTESTATION_CHANGED")
    a.need(a.current_main() == main, "PUBLICATION_MAIN_MOVED")
    latest, repeated = fresh_attestation(number, main, a.api, a.pages)
    a.need(observed == repeated and latest["head"]["sha"] == pr["head"]["sha"],
           "PUBLICATION_IDENTITY_MOVED")
    a.need(protection_snapshot(a.api, a.pages, main) == first_policy
           and a.current_main() == main, "PUBLICATION_POLICY_MOVED")
    decision = ci.publication_decision(latest, row, current_main=main,
                                       current_head=latest["head"]["sha"],
                                       protected_merge_allowed=True,
                                       source_verified=True)
    return {**decision, "schema": "janus.nimb.protected_scope_decision.r1",
            "verifier_sha": main, "source_run": row["source_run"],
            "source_attempt": row["source_attempt"],
            "attestation_run": attestation_run, "attestation_job": job,
            "attestation_sha256": digest(row), "protection": first_policy,
            "decision_run": os.environ.get("GITHUB_RUN_ID"),
            "training_authority": False}

def cli():
    a.need(os.environ.get("GITHUB_REPOSITORY") == a.n.REPO
           and os.environ.get("GITHUB_REF") == "refs/heads/main"
           and os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
           and os.environ.get("GITHUB_RUN_ATTEMPT") == "1", "PUBLICATION_TRUSTED_MAIN_ONLY")
    a.need(len(sys.argv) == 3 and all(a.n.ID.fullmatch(x) for x in sys.argv[1:]),
           "PUBLICATION_INPUT_ID")
    number, run = sys.argv[1:]
    a.need(run != os.environ.get("GITHUB_RUN_ID"), "PUBLICATION_SELF_ATTESTATION")
    main = a.current_main()
    a.need(os.environ.get("GITHUB_SHA") == main and a.n.out("rev-parse", "HEAD") == main,
           "PUBLICATION_VERIFIER_MOVED")
    print("NIMB_SOLO_PUBLICATION_DECISION " + json.dumps(make_decision(number, run, main),
                                                         sort_keys=True))

if __name__ == "__main__":
    cli()
