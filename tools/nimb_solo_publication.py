"""Separate fail-closed scope publication decision, read-only.

No GitHub write endpoint, no merge, no training, no NIMB policy substitution.
A live policy that is unavailable or permits unproven bypass is a HOLD.
"""
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from urllib.request import Request, build_opener
from urllib.error import HTTPError, URLError
from tools import nimb_review_admission as a
from tools import nimb_solo_ci_attestation as ci

WORKFLOW_PATH = ".github/workflows/nimb-solo-ci-attestation.yml"
WORKFLOW_ID = 473665538
MARKER = re.compile(r"^(?:\S+ )?NIMB_SOLO_CI_ATTESTATION (\{.*\})$")
DECISION_MARKER = re.compile(r"^(?:\S+ )?NIMB_SOLO_PUBLICATION_DECISION (\{.*\})$")
POLICY_ENDPOINT = "branches/main/protection"

def policy_read(path):
    """Use only the isolated administration-read credential, on the sole fixed GET endpoint."""
    a.need(path == POLICY_ENDPOINT, "PUBLICATION_POLICY_ENDPOINT")
    token = os.environ.get("NIMB_POLICY_READ_TOKEN")
    a.need(bool(token), "PUBLICATION_POLICY_TOKEN_MISSING")
    request = Request("https://api.github.com/repos/" + a.n.REPO + "/" + POLICY_ENDPOINT,
                      headers={"Authorization": "Bearer " + token,
                               "Accept": "application/vnd.github+json",
                               "X-GitHub-Api-Version": "2022-11-28",
                               "User-Agent": "JANUS-NIMB-policy-read"}, method="GET")
    try:
        with build_opener(a.NoRedirect()).open(request, timeout=30) as response:
            a.need(response.status == 200, "PUBLICATION_POLICY_RESPONSE")
            raw = response.read(1024 * 1024 + 1)
            a.need(len(raw) <= 1024 * 1024, "PUBLICATION_POLICY_SIZE")
            result = json.loads(raw)
            a.need(isinstance(result, dict), "PUBLICATION_POLICY_DATA")
            return result
    except HTTPError as exc:
        raise RuntimeError("NIMB_ADMISSION_HOLD:PUBLICATION_POLICY_HTTP:" + str(exc.code)) from None
    except (URLError, OSError, ValueError):
        raise RuntimeError("NIMB_ADMISSION_HOLD:PUBLICATION_POLICY_UNAVAILABLE") from None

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

def protection_snapshot(api, pages, main, *, policy_api=None):
    """Inspect effective server policy; never infer full rules from UI or partial branch summary."""
    branch = api("branches/main")
    a.need(branch.get("protected") is True
           and (branch.get("commit") or {}).get("sha") == main, "PUBLICATION_BRANCH_MOVED")
    protection = (policy_api or api)(POLICY_ENDPOINT)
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
    first_policy = protection_snapshot(a.api, a.pages, main, policy_api=policy_read)
    pr, observed = fresh_attestation(number, main, a.api, a.pages)
    a.need(observed == row, "PUBLICATION_ATTESTATION_CHANGED")
    a.need(a.current_main() == main, "PUBLICATION_MAIN_MOVED")
    latest, repeated = fresh_attestation(number, main, a.api, a.pages)
    a.need(observed == repeated and latest["head"]["sha"] == pr["head"]["sha"],
           "PUBLICATION_IDENTITY_MOVED")
    a.need(protection_snapshot(a.api, a.pages, main, policy_api=policy_read) == first_policy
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

def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        a.need(parsed.tzinfo is not None, "PUBLICATION_TIMESTAMP")
        return parsed.astimezone(timezone.utc)
    except (AttributeError, TypeError, ValueError):
        raise RuntimeError("NIMB_ADMISSION_HOLD:PUBLICATION_TIMESTAMP") from None

def decision_binding(decision, attestation, pr, source, base, run_id, job, attestation_job):
    """Validate a pre-merge decision against an already merged exact proposal.
    The job log is fetched from Actions; neither a PR comment nor a local
    receipt can provide publication authority.
    """
    policy = decision.get("protection") or {}
    head = pr["head"]["sha"]
    a.need(decision.get("schema") == "janus.nimb.protected_scope_decision.r1"
           and decision.get("status") == "PREMERGE_SCOPE_AUTHORIZED_NO_MERGE"
           and decision.get("pr") == pr["number"]
           and decision.get("head_sha") == head == source["proposal_sha"]
           and decision.get("base_sha") == base == source["source_sha"]
           and decision.get("verifier_sha") == base
           and decision.get("decision_run") == run_id
           and str(decision.get("source_run")) == str(source["run"])
           and str(decision.get("source_attempt")) == str(source["attempt"])
           and decision.get("merge_performed") is False
           and decision.get("main_admitted") is False
           and decision.get("promotion_authority") is False
           and decision.get("training_authority") is False, "PUBLICATION_DECISION_BINDING")
    a.need(attestation.get("head_sha") == head
           and str(attestation.get("source_run")) == str(source["run"])
           and str(attestation.get("source_attempt")) == str(source["attempt"])
           and decision.get("attestation_job") == attestation_job
           and decision.get("attestation_sha256") == digest(attestation),
           "PUBLICATION_DECISION_ATTESTATION")
    a.need(policy.get("branch") == "main" and policy.get("main_sha") == base
           and policy.get("strict") is True and policy.get("enforce_admins") is True
           and policy.get("required_check") == "hereditary-contract"
           and policy.get("required_check_app_id") == 15368
           and policy.get("ruleset_count") == 0
           and re.fullmatch(r"[0-9a-f]{64}", policy.get("policy_sha256") or ""),
           "PUBLICATION_DECISION_POLICY")
    a.need(timestamp(job.get("completed_at")) <= timestamp(pr.get("merged_at")),
           "PUBLICATION_DECISION_AFTER_MERGE")
    return {"kind": "trusted-protected-publication", "decision_run": run_id,
            "decision_job": str(job["id"]), "attestation_run": decision["attestation_run"],
            "policy_sha256": policy["policy_sha256"]}

def admitted_after_merge(pr, source, current):
    """Discover official authorization on the original main SHA and verify it.
    Direct research-spine only; existing other-lane human-review routes unchanged.
    """
    _, lane, run, attempt, transport = a.review_identity(pr["head"]["ref"])
    a.need(lane == "research-spine" and not transport
           and pr.get("state") == "closed" and pr.get("merged") is True
           and pr["base"]["ref"] == "main"
           and pr["base"]["repo"]["full_name"] == a.n.REPO
           and pr["head"]["repo"]["full_name"] == a.n.REPO
           and pr["head"]["sha"] == source["proposal_sha"]
           and str(source["run"]) == run and str(source["attempt"]) == attempt,
           "PUBLICATION_MERGED_SCOPE")
    base, merged = source["source_sha"], pr.get("merge_commit_sha") or ""
    a.need(a.n.SHA.fullmatch(base) and a.n.SHA.fullmatch(merged), "PUBLICATION_MERGED_SHAS")
    parents = a.n.out("rev-list", "--parents", "-n", "1", merged).split()
    a.need(len(parents) in (2, 3) and parents[0] == merged and parents[1] == base
           and a.ancestor(merged, current), "PUBLICATION_MERGED_BASE_DRIFT")
    # A changed or newly bypassable policy is a HOLD, not an approval.
    branch = a.api("branches/main")
    protection = branch.get("protection") or {}
    required = protection.get("required_status_checks") or {}
    a.need(branch.get("protected") is True and (branch.get("commit") or {}).get("sha") == current
           and required.get("enforcement_level") == "everyone"
           and required.get("checks") == [{"context": "hereditary-contract", "app_id": 15368}],
           "PUBLICATION_POSTMERGE_PROTECTION")
    ci.review_veto(a.pages("pulls/" + str(pr["number"]) + "/reviews"))
    candidates = a.pages("actions/workflows/" + str(WORKFLOW_ID)
                         + "/runs?event=workflow_dispatch&head_sha=" + base, "workflow_runs")
    matches = []
    for candidate in candidates:
        rid = str(candidate.get("id"))
        if not (a.n.ID.fullmatch(rid) and candidate.get("status") == "completed"
                and candidate.get("conclusion") == "success"
                and candidate.get("run_attempt") == 1
                and candidate.get("path") == WORKFLOW_PATH
                and candidate.get("workflow_id") == WORKFLOW_ID
                and candidate.get("event") == "workflow_dispatch"
                and candidate.get("head_branch") == "main"
                and candidate.get("head_sha") == base
                and (candidate.get("repository") or {}).get("full_name") == a.n.REPO
                and (candidate.get("head_repository") or {}).get("full_name") == a.n.REPO):
            continue
        jobs = a.pages("actions/runs/" + rid + "/attempts/1/jobs", "jobs")
        for job in jobs:
            if not (job.get("name") == "protected-publication-decision"
                    and job.get("status") == "completed" and job.get("conclusion") == "success"
                    and str(job.get("run_id")) == rid and job.get("run_attempt") == 1
                    and job.get("head_sha") == base and a.n.ID.fullmatch(str(job.get("id")))):
                continue
            rows = []
            for line in a.job_log(str(job["id"])).splitlines():
                match = DECISION_MARKER.fullmatch(a.ANSI.sub("", line))
                if match:
                    rows.append(json.loads(match[1]))
            matching = [r for r in rows if isinstance(r, dict) and r.get("pr") == pr["number"]]
            if not matching:
                continue
            a.need(len(rows) == 1 and len(matching) == 1, "PUBLICATION_DECISION_AMBIGUOUS")
            decision = matching[0]
            attestation_id = decision.get("attestation_run")
            a.need(isinstance(attestation_id, str) and attestation_id != rid,
                   "PUBLICATION_DECISION_SELF_ATTESTED")
            attestation, attestation_job = official_attestation(
                attestation_id, base, str(pr["number"]), a.api, a.pages, a.job_log)
            matches.append(decision_binding(decision, attestation, pr, source, base, rid,
                                            job, attestation_job))
    a.need(len(matches) == 1, "PUBLICATION_DECISION_MISSING_OR_AMBIGUOUS")
    a.need(a.current_main() == current, "PUBLICATION_POSTMERGE_MAIN_MOVED")
    latest = a.api("pulls/" + str(pr["number"]))
    a.need(latest.get("merged") is True and latest.get("state") == "closed"
           and latest.get("merge_commit_sha") == merged
           and latest.get("head", {}).get("sha") == source["proposal_sha"],
           "PUBLICATION_POSTMERGE_PR_MOVED")
    ci.review_veto(a.pages("pulls/" + str(pr["number"]) + "/reviews"))
    return matches[0]


def cli():
    a.need(os.environ.get("GITHUB_REPOSITORY") == a.n.REPO
           and os.environ.get("GITHUB_REF") == "refs/heads/main"
           and os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
           and os.environ.get("GITHUB_RUN_ATTEMPT") == "1", "PUBLICATION_TRUSTED_MAIN_ONLY")
    main = a.current_main()
    a.need(os.environ.get("GITHUB_SHA") == main and a.n.out("rev-parse", "HEAD") == main,
           "PUBLICATION_VERIFIER_MOVED")
    if sys.argv[1:] == ["--policy"]:
        first = protection_snapshot(a.api, a.pages, main, policy_api=policy_read)
        a.need(protection_snapshot(a.api, a.pages, main, policy_api=policy_read) == first
               and a.current_main() == main, "PUBLICATION_POLICY_MOVED")
        print("NIMB_SOLO_POLICY_READ " + json.dumps(first, sort_keys=True))
        return
    a.need(len(sys.argv) == 3 and all(a.n.ID.fullmatch(x) for x in sys.argv[1:]),
           "PUBLICATION_INPUT_ID")
    number, run = sys.argv[1:]
    a.need(run != os.environ.get("GITHUB_RUN_ID"), "PUBLICATION_SELF_ATTESTATION")
    print("NIMB_SOLO_PUBLICATION_DECISION " + json.dumps(make_decision(number, run, main),
                                                         sort_keys=True))

if __name__ == "__main__":
    cli()
