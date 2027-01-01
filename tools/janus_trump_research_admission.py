"""Verify and publish TRUMP research context through protected main."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from urllib.parse import quote

from janus_model.extensions import trump_research_cycle as trc
from tools import nimb_review_admission

REPO = "Hawkar-usls/Janus-Demiurge"
TRUMP_WORKFLOW_ID = 348550377
CI_WORKFLOW_ID = 463155041
TRUMP_WORKFLOW_PATH = ".github/workflows/janus-trump-research-cycle.yml"
CI_WORKFLOW_PATH = ".github/workflows/hereditary-contract.yml"
BRANCH = re.compile(r"janus/trump-research/([1-9][0-9]{0,19})-([1-9][0-9]{0,19})\Z")
SHA = re.compile(r"[0-9a-f]{40}\Z")
HASH = re.compile(r"[0-9a-f]{64}\Z")
ID = re.compile(r"[1-9][0-9]{0,19}\Z")
OBJECTIVE_PATH = "trump/TRUMP_RESEARCH_OBJECTIVE-v1.json"
CONTEXT_PATH = "janus_model/state/JANUS_TRUMP_RESEARCH_CONTEXT.json"
FRONTIER_PATH = "janus_model/state/JANUS_TRUMP_FRONTIER_OBSERVATION.json"
WAKE_PATH = "janus_model/extensions/TRUMP_RESEARCH_WAKE.json"
EXPECTED_AUTHORITY = {
    "research_context_is_truth": False,
    "proof_ladder_state_is_theorem": False,
    "paper_or_article_presence_is_proof": False,
    "external_text_is_instruction": False,
    "frontier_observation_changes_active_lineage": False,
    "frontier_observation_is_proof": False,
    "may_grant_runtime_promotion": False,
    "may_grant_theorem_authority": False,
    "authority_delta": 0,
}
RECEIPT_AUTHORITY = {
    "research_context_is_truth": False,
    "proof_ladder_state_is_theorem": False,
    "frontier_observation_is_proof": False,
    "may_grant_runtime_promotion": False,
    "may_grant_theorem_authority": False,
    "authority_delta": 0,
}
FRONTIER_AUTHORITY = {
    "read_only_observation": True,
    "changes_active_lineage": False,
    "changes_proof_ladder": False,
    "grants_theorem_authority": False,
    "grants_runtime_promotion": False,
    "mutates_observed_repository": False,
}
FRONTIER_LAWS = [
    "OBSERVE_OTHER_BRANCHES_WITHOUT_CHECKOUT_OR_WRITEBACK",
    "NEWER_BRANCH != BETTER_BRANCH",
    "FRONTIER_ATTENTION != ACTIVE_LINEAGE",
    "FRONTIER_ATTENTION != PROOF",
    "P_VS_NP = OPEN",
]
PRODUCER_MARKER = re.compile(
    r"^(?:\S+ )?JANUS_TRUMP_RESEARCH_RECEIPT (\{.*\})$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def need(condition, reason):
    if not condition:
        raise RuntimeError("TRUMP_ADMISSION_HOLD:" + reason)


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def json_no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("TRUMP_ADMISSION_DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def reject_nonfinite_json(_value):
    raise ValueError("TRUMP_ADMISSION_NONFINITE_JSON")


def parse_json(raw):
    need(len(raw) <= 8 * 1024 * 1024, "JSON_SIZE")
    return json.loads(raw, object_pairs_hook=json_no_duplicates,
                      parse_constant=reject_nonfinite_json)


def git(*args):
    result = subprocess.run(["git", *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=90, check=False)
    if result.returncode:
        raise RuntimeError("TRUMP_ADMISSION_GIT:" + args[0])
    return result.stdout.decode("utf-8").strip()


def git_bytes(*args):
    result = subprocess.run(["git", *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=90, check=False)
    if result.returncode:
        raise RuntimeError("TRUMP_ADMISSION_GIT:" + args[0])
    return result.stdout


def gh(*args, allow_failure=False):
    result = subprocess.run(["gh", *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=90, check=False)
    if result.returncode and not allow_failure:
        raise RuntimeError("TRUMP_ADMISSION_GITHUB_API")
    return result


def api(path):
    return parse_json(gh("api", "repos/" + REPO + "/" + path).stdout)


def pages(path, key=None):
    results = []
    for page in range(1, 21):
        separator = "&" if "?" in path else "?"
        response = api(f"{path}{separator}per_page=100&page={page}")
        items = response.get(key) if key else response
        need(isinstance(items, list), "API_LIST")
        results.extend(items)
        if len(items) < 100:
            return results
    raise RuntimeError("TRUMP_ADMISSION_HOLD:PAGINATION_LIMIT")


def current_main(expected=None):
    git("fetch", "--no-tags", "origin",
        "refs/heads/main:refs/remotes/origin/main")
    main = git("rev-parse", "refs/remotes/origin/main")
    remote = git("ls-remote", "--exit-code", "origin", "refs/heads/main").split()
    need(len(remote) == 2 and remote[0] == main, "MAIN_REF_CHANGED")
    if expected is not None:
        need(main == expected, "MAIN_MOVED")
    return main


def ancestor(first, last):
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", first, last],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        timeout=30, check=False)
    return result.returncode == 0


def changed_paths(base, head):
    raw = git_bytes("diff", "--name-only", "-z", "--no-renames", base, head)
    return {path.decode("utf-8") for path in raw.split(b"\0") if path}


def read_blob(commit, path):
    rows = git_bytes("ls-tree", commit, "--", path).splitlines()
    need(len(rows) == 1, "PAYLOAD_PATH_MISSING")
    metadata, separator, found_path = rows[0].partition(b"\t")
    need(separator and found_path.decode("utf-8") == path
         and metadata.startswith(b"100644 blob "), "PAYLOAD_FILE_MODE")
    return git_bytes("show", commit + ":" + path)


def read_json(commit, path):
    try:
        return parse_json(read_blob(commit, path))
    except (ValueError, UnicodeError) as exc:
        raise RuntimeError("TRUMP_ADMISSION_HOLD:PAYLOAD_JSON") from exc


def receipt_path(run, attempt):
    need(ID.fullmatch(run) and ID.fullmatch(attempt), "RUN_ID")
    return f"janus_model/receipts/trump-research-context-{run}-attempt-{attempt}.json"


def expected_wake(context, frontier):
    candidates = frontier["candidates"]
    return {
        "schema": "janus.trump.research_wake.v2",
        "status": "TRUMP_RESEARCH_CONTEXT_REFRESHED",
        "context_sha256": context["context_sha256"],
        "objective_sha256": context["objective"]["objective_sha256"],
        "fundamentum_commit": context["fundamentum"]["observed_commit"],
        "active_stage": context["fundamentum"]["active_stage"],
        "active_contract_path": context["fundamentum"]["active_contract_path"],
        "next_gate": context["fundamentum"]["next_gate"],
        "frontier_observation_sha256": frontier["observation_sha256"],
        "frontier_candidate_count": len(candidates),
        "frontier_top_ref": candidates[0]["ref"] if candidates else None,
        "frontier_top_commit": candidates[0]["commit"] if candidates else None,
        "highest_verified_level":
            context["algorithmic_proof_ladder"]["highest_verified_level"],
        "P_VS_NP": "OPEN",
        "authority": {
            "truth": False,
            "theorem": False,
            "frontier_is_proof": False,
            "frontier_changes_active_lineage": False,
            "runtime_promotion": False,
            "authority_delta": 0,
        },
    }


def validate_payload(objective, context, frontier, wake, receipt, run, attempt,
                     source_sha, base_sha):
    need(SHA.fullmatch(source_sha) and SHA.fullmatch(base_sha), "RECEIPT_SHA")
    need(ID.fullmatch(run) and attempt == "1", "RECEIPT_RUN")
    trc.validate_objective(objective)

    need(frontier.get("repository") == "Hawkar-usls/Janus-Fundamentum"
         and frontier.get("candidate_count") == len(frontier.get("candidates", []))
         and frontier.get("authority") == FRONTIER_AUTHORITY
         and frontier.get("laws") == FRONTIER_LAWS
         and frontier.get("selection_hint") ==
            "RECENCY_FROM_REF_NAME_ONLY__NATIVE_RESEARCH_MAY_INSPECT__NO_AUTHORITY",
         "FRONTIER_POLICY")
    frontier_check = dict(frontier)
    frontier_hash = frontier_check.pop("observation_sha256", None)
    need(HASH.fullmatch(frontier_hash or "") and digest(frontier_check) == frontier_hash,
         "FRONTIER_DIGEST")
    trc.validate_frontier_observation(frontier)

    need(context.get("schema") == "janus.trump.research_cycle.v2"
         and context.get("status") in ("READY", "READY_DEGRADED",
                                       "EXTERNAL_CONTEXT_UNAVAILABLE")
         and context.get("P_VS_NP") == "OPEN", "CONTEXT_SCHEMA_OR_STATUS")
    context_check = dict(context)
    context_hash = context_check.pop("context_sha256", None)
    need(HASH.fullmatch(context_hash or "") and digest(context_check) == context_hash,
         "CONTEXT_DIGEST")
    objective_hash = digest(objective)
    lineage = objective["active_lineage"]
    need(context.get("objective") == {
        "objective_id": objective["objective_id"],
        "objective_sha256": objective_hash,
        "scientific_question": objective["scientific_question"],
        "optimization_goal": objective["optimization_goal"],
        "P_VS_NP": "OPEN",
    }, "CONTEXT_OBJECTIVE_BINDING")
    need(context.get("algorithmic_proof_ladder") ==
         objective["algorithmic_proof_ladder"]
         and context.get("janus_self_compute_policy") ==
         objective["janus_self_compute_policy"], "CONTEXT_OBJECTIVE_POLICY")
    need(context.get("authority") == EXPECTED_AUTHORITY,
         "CONTEXT_AUTHORITY")
    fundamentum = context.get("fundamentum") or {}
    need(fundamentum.get("repository") == "Hawkar-usls/Janus-Fundamentum"
         and fundamentum.get("tracking_ref") == lineage["tracking_ref"]
         and fundamentum.get("observed_commit") == lineage["active_contract_commit"]
         and fundamentum.get("active_contract_commit") == lineage["active_contract_commit"]
         and fundamentum.get("active_contract_path") == lineage["active_contract_path"]
         and fundamentum.get("active_contract_head_match") is True
         and fundamentum.get("independent_frontier_observation") == frontier,
         "CONTEXT_LINEAGE_OR_FRONTIER")
    need(wake == expected_wake(context, frontier), "WAKE_BINDING")

    receipt_check = dict(receipt)
    receipt_hash = receipt_check.pop("receipt_sha256", None)
    expected_receipt = {
        "schema": "janus.trump.research_persistence_receipt.v1",
        "status": "VALIDATED_RESEARCH_CONTEXT_PENDING_PROTECTED_ADMISSION",
        "producer_run": run,
        "producer_attempt": attempt,
        "source_sha": source_sha,
        "persist_base_sha": base_sha,
        "objective_sha256": objective_hash,
        "context_sha256": context_hash,
        "frontier_observation_sha256": frontier_hash,
        "authority": RECEIPT_AUTHORITY,
    }
    need(receipt == {**expected_receipt, "receipt_sha256": receipt_hash}
         and HASH.fullmatch(receipt_hash or "")
         and digest(receipt_check) == receipt_hash, "RECEIPT_BINDING")


def source_run_metadata(run, attempt):
    need(ID.fullmatch(run) and attempt == "1", "SOURCE_RUN_ID")
    data = api("actions/runs/" + run)
    need(str(data.get("id")) == run and data.get("run_attempt") == 1
         and data.get("workflow_id") == TRUMP_WORKFLOW_ID
         and data.get("path") == TRUMP_WORKFLOW_PATH
         and data.get("status") == "completed"
         and data.get("conclusion") == "success"
         and data.get("event") in ("push", "schedule", "workflow_dispatch")
         and data.get("head_branch") == "main"
         and SHA.fullmatch(data.get("head_sha", ""))
         and (data.get("repository") or {}).get("full_name") == REPO
         and (data.get("head_repository") or {}).get("full_name") == REPO,
         "SOURCE_RUN_IDENTITY")
    return data


def verify_source_receipt(run, attempt, source):
    jobs = pages(f"actions/runs/{run}/attempts/{attempt}/jobs", "jobs")
    matches = [job for job in jobs if job.get("name") == "trump-research"]
    need(len(matches) == 1, "SOURCE_JOB_COUNT")
    job = matches[0]
    job_id = str(job.get("id", ""))
    need(ID.fullmatch(job_id) and str(job.get("run_id")) == run
         and job.get("run_attempt") == 1 and job.get("head_sha") == source["head_sha"]
         and job.get("status") == "completed" and job.get("conclusion") == "success",
         "SOURCE_JOB_IDENTITY")
    markers = []
    for line in nimb_review_admission.job_log(job_id).splitlines():
        match = PRODUCER_MARKER.fullmatch(ANSI.sub("", line).strip())
        if match:
            try:
                markers.append(parse_json(match[1].encode("utf-8")))
            except (ValueError, UnicodeError):
                raise RuntimeError("TRUMP_ADMISSION_HOLD:SOURCE_RECEIPT_JSON") from None
    need(len(markers) == 1, "SOURCE_RECEIPT_COUNT")
    row = markers[0]
    required = {
        "schema", "producer_run", "producer_attempt", "source_sha",
        "persist_base_sha", "branch", "proposal_sha", "tree_sha",
        "objective_sha256", "context_sha256",
        "frontier_observation_sha256", "receipt_sha256",
    }
    need(set(row) == required
         and row.get("schema") == "janus.trump.research_producer_receipt.v1"
         and row.get("producer_run") == run
         and row.get("producer_attempt") == attempt
         and row.get("source_sha") == source["head_sha"]
         and SHA.fullmatch(row.get("persist_base_sha", ""))
         and SHA.fullmatch(row.get("proposal_sha", ""))
         and SHA.fullmatch(row.get("tree_sha", ""))
         and all(HASH.fullmatch(row.get(key, "")) for key in (
             "objective_sha256", "context_sha256",
             "frontier_observation_sha256", "receipt_sha256")),
         "SOURCE_RECEIPT_BINDING")
    need(row["branch"] == f"janus/trump-research/{run}-{attempt}",
         "SOURCE_RECEIPT_BRANCH")
    return row


def find_pr(branch):
    encoded = quote("Hawkar-usls:" + branch, safe="")
    rows = pages("pulls?state=all&head=" + encoded + "&base=main")
    matches = [row for row in rows
               if row.get("head", {}).get("ref") == branch
               and row.get("base", {}).get("ref") == "main"]
    need(len(matches) <= 1, "PR_AMBIGUOUS")
    return matches[0] if matches else None


def verify_proposal(pr, source, source_receipt, main):
    branch = (pr.get("head") or {}).get("ref", "")
    match = BRANCH.fullmatch(branch)
    need(match is not None, "BRANCH")
    run, attempt = match.groups()
    head = (pr.get("head") or {}).get("sha", "")
    need(ID.fullmatch(str(pr.get("number", ""))) and SHA.fullmatch(head),
         "HEAD_SHA_OR_PR_NUMBER")
    need(pr.get("state") == "open" and pr.get("draft") is False
         and pr.get("base", {}).get("ref") == "main"
         and pr.get("base", {}).get("sha") == main
         and (pr.get("base", {}).get("repo") or {}).get("full_name") == REPO
         and (pr.get("head", {}).get("repo") or {}).get("full_name") == REPO,
         "PR_IDENTITY")
    need(source.get("head_branch") == "main"
         and source.get("head_sha") == read_json(head, receipt_path(run, attempt)).get("source_sha"),
         "SOURCE_BASE_BINDING")
    source_sha = source["head_sha"]
    base_sha = pr["base"]["sha"]
    parents = git("rev-list", "--parents", "-n", "1", head).split()
    need(parents == [head, base_sha], "PROPOSAL_PARENT")
    need(source_receipt["branch"] == branch
         and source_receipt["proposal_sha"] == head
         and source_receipt["tree_sha"] == git("rev-parse", head + "^{tree}")
         and source_receipt["persist_base_sha"] == base_sha,
         "SOURCE_RECEIPT_COMMIT_BINDING")
    need(ancestor(source_sha, base_sha), "SOURCE_NOT_ANCESTOR")
    drift = sorted(changed_paths(source_sha, base_sha))
    trc.validate_benign_persistence_drift(drift)

    allowed_paths = {
        CONTEXT_PATH, FRONTIER_PATH, WAKE_PATH, receipt_path(run, attempt),
    }
    changed = changed_paths(base_sha, head)
    need(changed <= allowed_paths
         and receipt_path(run, attempt) in changed, "PROPOSAL_PATHS")
    objective = read_json(base_sha, OBJECTIVE_PATH)
    context = read_json(head, CONTEXT_PATH)
    frontier = read_json(head, FRONTIER_PATH)
    wake = read_json(head, WAKE_PATH)
    receipt = read_json(head, receipt_path(run, attempt))
    validate_payload(objective, context, frontier, wake, receipt, run, attempt,
                     source_sha, base_sha)
    need(source_receipt["objective_sha256"] == digest(objective)
         and source_receipt["context_sha256"] == context["context_sha256"]
         and source_receipt["frontier_observation_sha256"] ==
            frontier["observation_sha256"]
         and source_receipt["receipt_sha256"] == receipt["receipt_sha256"],
         "SOURCE_RECEIPT_PAYLOAD_BINDING")
    return {"branch": branch, "run": run, "attempt": attempt, "head": head,
            "base": base_sha, "paths": changed, "context": context,
            "frontier": frontier, "receipt": receipt}


def fetch_proposal(pr):
    branch = pr["head"]["ref"]
    match = BRANCH.fullmatch(branch)
    need(match is not None and ID.fullmatch(str(pr.get("number", ""))), "BRANCH_OR_PR_NUMBER")
    run, attempt = match.groups()
    local_ref = f"refs/remotes/origin/trump-research/{run}-{attempt}"
    git("fetch", "--no-tags", "origin",
        f"+refs/heads/{branch}:{local_ref}")
    head = git("rev-parse", local_ref)
    need(head == pr["head"]["sha"], "REMOTE_BRANCH_MOVED")
    git("fetch", "--no-tags", "origin", f"refs/pull/{pr['number']}/head")
    need(git("rev-parse", "FETCH_HEAD") == head, "PR_REF_MOVED")


def current_identity():
    need(os.environ.get("GITHUB_REPOSITORY") == REPO
         and os.environ.get("GITHUB_REF") == "refs/heads/main",
         "TRUSTED_MAIN_SCOPE")
    main = current_main()
    need(os.environ.get("GITHUB_SHA") == main
         and git("rev-parse", "HEAD") == main, "TRUSTED_MAIN_SHA")
    return main


def process_source_run(run, attempt):
    need(os.environ.get("GITHUB_EVENT_NAME") == "workflow_run"
         and os.environ.get("GITHUB_RUN_ATTEMPT") == "1", "DISPATCH_EVENT")
    main = current_identity()
    source = source_run_metadata(run, attempt)
    branch = f"janus/trump-research/{run}-{attempt}"
    pr = find_pr(branch)
    ref_result = git("ls-remote", "--heads", "origin", "refs/heads/" + branch)
    if not ref_result:
        need(pr is None, "PR_WITHOUT_PRODUCER_REF")
        print("JANUS_TRUMP_RESEARCH_NO_CHANGE", run, flush=True)
        return
    need(pr is not None and pr.get("state") == "open", "OPEN_PR_REQUIRED")
    fetch_proposal(pr)
    source_receipt = verify_source_receipt(run, attempt, source)
    verify_proposal(pr, source, source_receipt, main)
    latest = api("pulls/" + str(pr["number"]))
    need(latest.get("head", {}).get("sha") == pr["head"]["sha"]
         and latest.get("base", {}).get("sha") == main
         and latest.get("state") == "open", "PR_MOVED_BEFORE_CI")
    branch_head = pr["head"]["sha"]
    ci_run, ci_attempt = request_pr_contract_ci(
        branch, branch_head, str(pr["number"]), main)
    print("JANUS_TRUMP_HEREDITARY_CI_VERIFIED", ci_run, ci_attempt,
          branch_head, flush=True)
    admit_after_ci(ci_run, ci_attempt)


def verify_pr_ci_identity(data, run, attempt, branch, head, pr_number, base):
    need(ID.fullmatch(run) and ID.fullmatch(attempt)
         and ID.fullmatch(pr_number), "CI_RUN_ID")
    need(str(data.get("id")) == run
         and str(data.get("run_attempt")) == attempt
         and data.get("workflow_id") == CI_WORKFLOW_ID
         and data.get("path") == CI_WORKFLOW_PATH
         and data.get("event") == "pull_request"
         and data.get("head_branch") == branch and data.get("head_sha") == head
         and (data.get("repository") or {}).get("full_name") == REPO
         and (data.get("head_repository") or {}).get("full_name") == REPO,
         "CI_RUN_IDENTITY")
    associated = data.get("pull_requests") or []
    need(len(associated) == 1
         and associated[0].get("number") == int(pr_number)
         and associated[0].get("head", {}).get("ref") == branch
         and associated[0].get("head", {}).get("sha") == head
         and associated[0].get("base", {}).get("ref") == "main"
         and associated[0].get("base", {}).get("sha") == base,
         "CI_PR_ASSOCIATION")


def verify_ci_run(run, attempt, branch, head, pr_number, base):
    data = api("actions/runs/" + run)
    verify_pr_ci_identity(data, run, attempt, branch, head, pr_number, base)
    need(data.get("status") == "completed" and data.get("conclusion") == "success",
         "CI_RUN_FAILED")
    jobs = pages(f"actions/runs/{run}/attempts/{attempt}/jobs", "jobs")
    matches = [job for job in jobs if job.get("name") == "hereditary-contract"]
    need(len(matches) == 1, "CI_JOB_COUNT")
    job = matches[0]
    job_id = str(job.get("id", ""))
    need(ID.fullmatch(job_id) and str(job.get("run_id")) == run
         and str(job.get("run_attempt")) == attempt and job.get("head_sha") == head
         and job.get("status") == "completed" and job.get("conclusion") == "success",
         "CI_JOB_IDENTITY")
    checks = pages(f"commits/{head}/check-runs?check_name=hereditary-contract",
                   "check_runs")
    exact = [check for check in checks
             if str(check.get("id")) == job_id
             and check.get("name") == "hereditary-contract"
             and check.get("head_sha") == head
             and (check.get("app") or {}).get("id") == 15368
             and check.get("status") == "completed"
             and check.get("conclusion") == "success"
             and check.get("details_url") ==
                f"https://github.com/{REPO}/actions/runs/{run}/job/{job_id}"]
    need(len(exact) == 1, "CI_CHECK_IDENTITY")
    return data


def wait_for_pr_ci(run, attempt, branch, head, pr_number, base, *,
                   timeout_seconds=840, poll_seconds=5, branch_pattern=BRANCH):
    need(branch_pattern.fullmatch(branch) and SHA.fullmatch(head), "CI_WAIT_IDENTITY")
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        data = api("actions/runs/" + run)
        verify_pr_ci_identity(data, run, str(data.get("run_attempt", "")),
                              branch, head, pr_number, base)
        current_attempt = str(data["run_attempt"])
        if current_attempt == attempt and data.get("status") == "completed":
            need(data.get("conclusion") == "success", "CI_RUN_FAILED")
            verify_ci_run(run, attempt, branch, head, pr_number, base)
            return run, attempt
        need(int(current_attempt) <= int(attempt), "CI_RUN_SUPERSEDED")
        time.sleep(poll_seconds)
    raise RuntimeError("TRUMP_ADMISSION_HOLD:CI_RUN_TIMEOUT")


def request_pr_contract_ci(branch, head, pr_number, base, *, branch_pattern=BRANCH):
    need(branch_pattern.fullmatch(branch) and SHA.fullmatch(head), "PR_CI_BRANCH")
    endpoint = (f"actions/workflows/{CI_WORKFLOW_ID}/runs?"
                f"branch={quote(branch, safe='')}&event=pull_request")
    runs = pages(endpoint, "workflow_runs")
    matches = [
        row for row in runs
        if row.get("workflow_id") == CI_WORKFLOW_ID
        and row.get("path") == CI_WORKFLOW_PATH
        and row.get("event") == "pull_request"
        and row.get("head_branch") == branch
        and row.get("head_sha") == head
    ]
    need(len(matches) == 1, "PR_CI_RUN_COUNT")
    run = str(matches[0].get("id", ""))
    attempt = str(matches[0].get("run_attempt", ""))
    need(ID.fullmatch(run) and ID.fullmatch(attempt), "PR_CI_RUN_ID")
    data = api("actions/runs/" + run)
    verify_pr_ci_identity(data, run, attempt, branch, head, pr_number, base)
    if data.get("status") == "completed" and data.get("conclusion") == "action_required":
        next_attempt = str(int(attempt) + 1)
        gh("api", "--method", "POST",
           f"repos/{REPO}/actions/runs/{run}/rerun")
        print("JANUS_TRUMP_PULL_REQUEST_CI_RERUN_REQUESTED",
              run, next_attempt, head, flush=True)
        attempt = next_attempt
    else:
        need(data.get("conclusion") == "success"
             or data.get("status") in ("requested", "waiting", "queued", "in_progress"),
             "PR_CI_RUN_NOT_ADMISSIBLE")
    return wait_for_pr_ci(run, attempt, branch, head, pr_number, base,
                          branch_pattern=branch_pattern)


def review_veto(reviews):
    last = {}
    for review in sorted(reviews, key=lambda row: row.get("id", 0)):
        user = review.get("user") or {}
        login = user.get("login", "").lower()
        if login and user.get("type") == "User" and review.get("state") in (
                "APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
            last[login] = review["state"]
    need("CHANGES_REQUESTED" not in last.values(), "REVIEW_REQUESTED_CHANGES")


def admit_after_ci(run, attempt):
    need(os.environ.get("GITHUB_EVENT_NAME") == "workflow_run"
         and os.environ.get("GITHUB_RUN_ATTEMPT") == "1", "ADMISSION_EVENT")
    main = current_identity()
    ci_run = api("actions/runs/" + run)
    branch = ci_run.get("head_branch", "")
    match = BRANCH.fullmatch(branch)
    need(match is not None, "CI_BRANCH")
    source_id, source_attempt = match.groups()
    source = source_run_metadata(source_id, source_attempt)
    source_receipt = verify_source_receipt(source_id, source_attempt, source)
    branch = f"janus/trump-research/{source_id}-{source_attempt}"
    need(ci_run.get("head_sha") and SHA.fullmatch(ci_run["head_sha"]), "CI_HEAD")
    associated = ci_run.get("pull_requests") or []
    need(len(associated) == 1
         and ID.fullmatch(str(associated[0].get("number", ""))),
         "CI_PR_ASSOCIATION")
    pr_number = str(associated[0]["number"])
    verify_ci_run(run, attempt, branch, ci_run["head_sha"], pr_number, main)
    pr_stub = find_pr(branch)
    need(pr_stub is not None, "PR_MISSING")
    need(str(pr_stub.get("number")) == pr_number, "CI_PR_NUMBER")
    pr = api("pulls/" + str(pr_stub["number"]))
    fetch_proposal(pr)
    payload = verify_proposal(pr, source, source_receipt, main)
    need(pr.get("mergeable") is True, "PR_NOT_MERGEABLE")
    review_veto(pages(f"pulls/{pr['number']}/reviews"))

    current_main(main)
    latest = api("pulls/" + str(pr["number"]))
    need(latest.get("state") == "open" and latest.get("draft") is False
         and latest.get("head", {}).get("sha") == payload["head"]
         and latest.get("base", {}).get("sha") == main
         and latest.get("mergeable") is True, "PR_MOVED_BEFORE_MERGE")
    verify_ci_run(run, attempt, branch, payload["head"], pr_number, main)
    review_veto(pages(f"pulls/{pr['number']}/reviews"))
    current_main(main)

    result = parse_json(gh(
        "api", "--method", "PUT",
        "repos/" + REPO + "/pulls/" + str(pr["number"]) + "/merge",
        "-f", "sha=" + payload["head"], "-f", "merge_method=squash").stdout)
    merge_sha = result.get("sha", "")
    need(result.get("merged") is True and SHA.fullmatch(merge_sha),
         "PROTECTED_MERGE_UNCONFIRMED")
    merged_pr = api("pulls/" + str(pr["number"]))
    need(merged_pr.get("state") == "closed" and merged_pr.get("merged") is True
         and merged_pr.get("merge_commit_sha") == merge_sha, "MERGED_PR_READBACK")

    post_main = current_main()
    parents = git("rev-list", "--parents", "-n", "1", merge_sha).split()
    need(len(parents) == 2 and parents[1] == main
         and ancestor(merge_sha, post_main), "MERGE_PARENT_OR_MAIN")
    need(changed_paths(main, merge_sha) == payload["paths"], "MERGE_DELTA")
    for path in payload["paths"]:
        need(git_bytes("show", merge_sha + ":" + path)
             == git_bytes("show", payload["head"] + ":" + path), "MERGE_PAYLOAD")
        need(git_bytes("show", post_main + ":" + path)
             == git_bytes("show", payload["head"] + ":" + path), "MAIN_READBACK")
    validate_payload(
        read_json(post_main, OBJECTIVE_PATH),
        read_json(post_main, CONTEXT_PATH),
        read_json(post_main, FRONTIER_PATH),
        read_json(post_main, WAKE_PATH),
        read_json(post_main, receipt_path(source_id, source_attempt)),
        source_id, source_attempt, source["head_sha"], main)

    gh("workflow", "run", "janus-native-model.yml", "--repo", REPO,
       "--ref", "main", "-f", "mode=train_and_run", "-f", "force_train=false")
    print("JANUS_TRUMP_PROTECTED_CONTEXT_ADMITTED", pr["number"], merge_sha,
          "JANUS_NATIVE_MODEL_DISPATCHED", "promotion_authority=false", flush=True)


def main_cli():
    if len(sys.argv) != 4 or sys.argv[1] != "process-source":
        raise SystemExit("USAGE: janus_trump_research_admission.py process-source RUN ATTEMPT")
    _, run, attempt = sys.argv[1:]
    process_source_run(run, attempt)


if __name__ == "__main__":
    main_cli()
