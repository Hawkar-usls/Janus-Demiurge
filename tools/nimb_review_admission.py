"""Review custody and restart for selected NIMB research lanes.
No update to main, merge, approval, checkpoint promotion or method override.
Only receipt-backed proposals from completed canonical Actions runs qualify.
"""
import argparse
import http.client
import json
import os
import re
import subprocess
import time
from urllib.parse import quote, urlsplit
from urllib.error import HTTPError, URLError
from urllib.request import Request, HTTPRedirectHandler, build_opener
from tools import nimb_review_staging as n

PREFIX = "janus/nimb-review/"
TRANSPORT_PREFIX = "janus/nimb-transport/"
# Only the two non-promoting evidence lanes with immutable staged receipts.
TRANSPORT_LANES = frozenset(("conductor", "research-spine"))
MAX_TRANSPORT_MERGES = 8
BRANCH = re.compile(r"janus/nimb-review/([a-zA-Z0-9_-]+)/([1-9][0-9]{0,19})-([1-9][0-9]{0,19})\Z")
SOURCE = {
    "conductor": "janus-demiurge-conductor.yml",
    "research-spine": "janus-research-spine.yml",
    "native-observability": "janus-native-observability.yml",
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
    # Never expose source logs, event payloads, redirect URLs, or API error
    # bodies. A fixed status class is sufficient for repair diagnostics.
    result = subprocess.run(["gh", "api", *args], capture_output=True,
                            timeout=90, check=False)
    if result.returncode != 0:
        match = re.search(rb"\(HTTP ([1-5][0-9]{2})\)", result.stderr)
        status = match[1].decode("ascii") if match else "UNKNOWN"
        raise RuntimeError("NIMB_ADMISSION_HOLD:GITHUB_API:" + status)
    need(len(result.stdout) <= 32 * 1024 * 1024, "API_SIZE")
    return result.stdout.decode("utf-8")


class NoRedirect(HTTPRedirectHandler):
    # Follow GitHub's expiring signed redirect explicitly. In particular,
    # never forward the repository token to a storage host.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def signed_log_url(value):
    try:
        parsed = urlsplit(value)
        host = parsed.hostname or ""
        return (parsed.scheme == "https" and parsed.username is None
                and parsed.password is None and parsed.port in (None, 443)
                and not parsed.fragment and any(host.endswith(suffix) for suffix in (
                    ".blob.core.windows.net", ".githubusercontent.com",
                    ".github.com", ".amazonaws.com")))
    except (ValueError, TypeError):
        return False


def download_job_log(jid):
    """Fetch the official job log, not a replacement artifact or branch.
    API credentials are used only for the initial api.github.com request.
    No signed URLs, response bodies or transport exception text are logged.
    """
    need(n.ID.fullmatch(jid), "JOB_ID")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    need(bool(token), "LOG_TOKEN")
    url = f"https://api.github.com/repos/{n.REPO}/actions/jobs/{jid}/logs"
    opener = build_opener(NoRedirect())
    headers = {"Authorization": "Bearer " + token,
               "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28",
               "User-Agent": "JANUS-NIMB-review"}
    limit = 32 * 1024 * 1024
    for hop in range(3):
        try:
            with opener.open(Request(url, headers=headers), timeout=30) as response:
                need(response.status == 200, "LOG_RESPONSE")
                raw = response.read(limit + 1)
                need(len(raw) <= limit, "API_SIZE")
                return raw.decode("utf-8")
        except HTTPError as exc:
            code = exc.code
            location = exc.headers.get("Location") if exc.headers is not None else None
            exc.close()
            if code not in (301, 302, 303, 307, 308):
                raise RuntimeError("NIMB_ADMISSION_HOLD:GITHUB_API:" + str(code)) from None
            need(hop < 2 and signed_log_url(location), "LOG_REDIRECT")
            url = location
            # Rebuild headers from scratch: not even the GitHub API
            # version header or Authorization is sent to the signed URL.
            headers = {"Accept": "application/octet-stream",
                       "User-Agent": "JANUS-NIMB-review"}
        except TimeoutError:
            raise RuntimeError("NIMB_ADMISSION_HOLD:GITHUB_API:TIMEOUT") from None
        except (URLError, OSError, http.client.HTTPException):
            raise RuntimeError("NIMB_ADMISSION_HOLD:GITHUB_API:UNKNOWN") from None
        except UnicodeError:
            raise RuntimeError("NIMB_ADMISSION_HOLD:LOG_ENCODING") from None
    raise RuntimeError("NIMB_ADMISSION_HOLD:LOG_REDIRECT")


def job_log(jid):
    """Read immutable completed-job logs with a bounded visibility retry.

    Never retry a state-changing API operation. A missing/unreadable log
    is not evidence; exhaustion, permission failures and invalid data HOLD.
    """
    need(n.ID.fullmatch(jid), "JOB_ID")
    transient = {"404", "409", "425", "429", "500", "502", "503", "504", "UNKNOWN", "TIMEOUT"}
    for attempt, delay in enumerate((0, 5, 15, 30), 1):
        if delay:
            time.sleep(delay)
        try:
            return download_job_log(jid)
        except RuntimeError as exc:
            prefix = "NIMB_ADMISSION_HOLD:GITHUB_API:"
            if not str(exc).startswith(prefix):
                raise
            code = str(exc).removeprefix(prefix)
            if code not in transient:
                raise
        print("NIMB_JOB_LOG_READ_HOLD", jid, "attempt=" + str(attempt),
              "status=" + code, flush=True)
    raise RuntimeError("NIMB_ADMISSION_HOLD:JOB_LOG_UNAVAILABLE")


def staged_refs(run, attempt, path):
    """Discover eligible durable refs, without treating a ref as authority."""
    pattern = f"refs/heads/{PREFIX}*/{run}-{attempt}"
    listing = n.git("ls-remote", "--refs", "origin", pattern).stdout.decode("ascii")
    found = {}
    for line in listing.splitlines():
        fields = line.split("\t")
        need(len(fields) == 2 and n.SHA.fullmatch(fields[0])
             and fields[1].startswith("refs/heads/"), "STAGED_REF_LIST")
        sha, full = fields
        ref = full.removeprefix("refs/heads/")
        match = BRANCH.fullmatch(ref)
        need(match is not None and match[2] == run and match[3] == attempt,
             "STAGED_REF_LIST")
        lane = match[1]
        if lane not in SOURCE:
            continue
        need(path == ".github/workflows/" + SOURCE[lane], "STAGED_REF_WORKFLOW")
        need(ref not in found, "STAGED_REF_DUPLICATE")
        found[ref] = sha
    return found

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

def review_identity(ref):
    """Keep producer refs create-only; a carrier has a distinct review identity."""
    if ref.startswith(TRANSPORT_PREFIX):
        original = PREFIX + ref.removeprefix(TRANSPORT_PREFIX)
        lane, run, attempt = identity(original)
        need(lane in TRANSPORT_LANES, "TRANSPORT_LANE")
        return original, lane, run, attempt, True
    lane, run, attempt = identity(ref)
    return ref, lane, run, attempt, False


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

def receipts(run, attempt, main, *, staged_only=False):
    data = source_run(run, attempt, main)
    path = data.get("path")
    need(path in {".github/workflows/" + x for x in SOURCE.values()}, "SOURCE_WORKFLOW")
    # Proposal creation only: without any eligible durable ref there is
    # nothing to publish. Review/readback still require the original logs,
    # even if a reviewed branch has since been deleted.
    if staged_only:
        expected = staged_refs(run, attempt, path)
        if not expected:
            print("NIMB_NO_ELIGIBLE_STAGED_REF", run, attempt, flush=True)
            return {}
    records = {}
    for job in pages(f"actions/runs/{run}/attempts/{attempt}/jobs", "jobs"):
        if job.get("conclusion") not in ("success", "failure"):
            continue
        jid = str(job.get("id", ""))
        need(n.ID.fullmatch(jid), "JOB_ID")
        for row in log_records(job_log(jid)):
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
    if staged_only:
        need(staged_refs(run, attempt, path) == expected, "STAGED_REFS_CHANGED")
        need(all(ref in records and records[ref]["proposal_sha"] == sha
                 for ref, sha in expected.items()), "STAGED_RECEIPT_MISSING_OR_CHANGED")
        # Do not create proposals for a previously removed branch.
        records = {ref: records[ref] for ref in expected}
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
    if row["ref"].startswith("refs/heads/" + PREFIX + "native-observability/"):
        # Telemetry and decisions describe a particular canonical checkpoint and
        # counters. A newer generation or state revision requires a fresh observation.
        dependencies = ("janus_model/checkpoints/promoted.pt",
                        "janus_model/state/JANUS_MODEL_STATE.json")
        need(all(entry(row["source_sha"], p) and
                 entry(row["source_sha"], p) == entry(main, p)
                 for p in dependencies), "OBSERVABILITY_CHECKPOINT_OR_STATE_MOVED")

def verify_transport(row, head, main, changed):
    """Verify the entire bounded merge-carrier ancestry, not a rebase or new evidence.

    Every carrier commit is a two-parent merge: previous carrier/original
    proposal first, canonical main snapshot second. Its tree is exactly the
    canonical snapshot plus the original allowlisted payload. Original staged
    receipt and producer ref are never updated, and exact-head approval stays
    mandatory after merge.
    """
    original = row["proposal_sha"]
    need(head != original and n.SHA.fullmatch(head), "TRANSPORT_HEAD")
    node = head
    newer_base = None
    for _ in range(MAX_TRANSPORT_MERGES):
        parents = n.out("rev-list", "--parents", "-n", "1", node).split()
        need(len(parents) == 3 and parents[0] == node, "TRANSPORT_PARENTS")
        previous, base = parents[1:]
        need(base != original and ancestor(row["source_sha"], base)
             and ancestor(base, main) and not ancestor(original, base),
             "TRANSPORT_CANONICAL_BASE")
        if newer_base is not None:
            need(base != newer_base and ancestor(base, newer_base),
                 "TRANSPORT_BASE_ORDER")
        freshness(row, base, changed)
        need(paths(base, node) == changed, "TRANSPORT_EXTRA_PATHS")
        need(all(entry(node, p) == entry(original, p) for p in changed),
             "TRANSPORT_PAYLOAD_MISMATCH")
        if previous == original:
            return
        newer_base, node = base, previous
    need(False, "TRANSPORT_CHAIN_LIMIT")


def propose_one(ref, row, main):
    # Do not recreate a closed/rejected PR or issue a duplicate.
    existing = pages("pulls?state=all&head=" + quote("Hawkar-usls:" + ref, safe="") + "&base=main")
    if existing:
        need(len(existing) == 1 and existing[0]["head"]["sha"] == row["proposal_sha"],
             "EXISTING_PR_CONFLICT")
        print("NIMB_REVIEW_ALREADY_EXISTS", ref)
        return existing[0] if existing[0].get("state") == "open" else None
    n.git("fetch", "--no-tags", "origin", "refs/heads/" + ref)
    need(n.out("rev-parse", "FETCH_HEAD") == row["proposal_sha"]
         and n.remote_head("refs/heads/" + ref) == row["proposal_sha"], "REF_CHANGED")
    changed = validate(row, main)
    freshness(row, main, changed)
    need(current_main() == main, "MAIN_CHANGED")
    title = "NIMB review: " + row["lane"] + " " + row["run"]
    review = ("Automated protected admission is required. " if row["lane"] == "conductor"
              else "Independent review of exact head is required. ")
    body = ("Evidence proposal only. " + review +
            "No promotion or training authority.\n\nSource receipt:\n"
            + json.dumps(row, sort_keys=True))
    created = json.loads(gh("-X", "POST", "repos/" + n.REPO + "/pulls",
                            "-f", "title=" + title, "-f", "body=" + body,
                            "-f", "head=" + ref, "-f", "base=main"))
    need(created.get("head", {}).get("sha") == row["proposal_sha"], "PR_HEAD")
    print("NIMB_REVIEW_PR", created["number"], row["proposal_sha"])
    return created

def proposal_hold_reason(exc):
    """Emit only fixed internal reason codes, never API bodies or secrets."""
    if isinstance(exc, RuntimeError) and re.fullmatch(
            r"NIMB_(?:ADMISSION_HOLD:[A-Z0-9_]+(?::[A-Z0-9_]+)?|REVIEW_[A-Z0-9_]+)", str(exc)):
        return str(exc)
    if isinstance(exc, subprocess.TimeoutExpired):
        return "TIMEOUT"
    if isinstance(exc, ValueError):
        return "VALUE_ERROR"
    return "RUNTIME_ERROR"


def propose(run):
    need(n.ID.fullmatch(run), "RUN_ID")
    main = current_main()
    failures = []
    for ref, row in receipts(run, "1", main, staged_only=True).items():
        try:
            propose_one(ref, row, main)
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            print("NIMB_PROPOSAL_HOLD", ref, "reason=" + proposal_hold_reason(exc), flush=True)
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

def same_pr_identity(before, after, *, after_merge):
    """An open PR's merge_commit_sha is a transient GitHub test-merge object.

    Bind the exact PR, head and base (including repository and ref), draft
    state and actual merged flag on both reads. Only a closed, actually
    merged PR has a durable merge commit identity. Never use a provisional
    merge SHA as evidence of publication or ignore a real merged SHA.
    """
    def endpoint(row, key):
        value = row.get(key) or {}
        return (value.get("sha"), value.get("ref"),
                (value.get("repo") or {}).get("full_name"))

    if (before.get("number") != after.get("number")
            or before.get("draft") != after.get("draft")
            or endpoint(before, "head") != endpoint(after, "head")
            or endpoint(before, "base") != endpoint(after, "base")):
        return False
    if after_merge:
        merged = before.get("merge_commit_sha")
        return (before.get("state") == after.get("state") == "closed"
                and before.get("merged") is True and after.get("merged") is True
                and isinstance(merged, str) and n.SHA.fullmatch(merged) is not None
                and after.get("merge_commit_sha") == merged)
    return (before.get("state") == after.get("state") == "open"
            and before.get("merged") is False and after.get("merged") is False)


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
    # Research Spine's reviewed wake extension already triggers Native on main
    # (or the ordinary hourly gate if unchanged). Never dispatch it twice.
    if lane.startswith("survive-worker-"):
        return "janus-survive-r6c-mesh.yml"
    if lane in ("survive-comparison", "outcome-learning", "native-reservation"):
        return "janus-native-model.yml"
    return None

def verify(number, after_merge, *, dispatch=True, expected_head=None, expected_merge=None):
    need(n.ID.fullmatch(number), "PR_NUMBER")
    main = current_main()
    pr = api("pulls/" + number)
    head = pr["head"]
    if expected_head is not None:
        need(head["sha"] == expected_head, "CI_PR_HEAD")
    if expected_merge is not None:
        need(after_merge and pr.get("merge_commit_sha") == expected_merge, "CI_PR_MERGE")
    ref = head["ref"]
    original_ref, lane, run, attempt, transport = review_identity(ref)
    need(pr["base"]["ref"] == "main" and pr["base"]["repo"]["full_name"] == n.REPO
         and head["repo"]["full_name"] == n.REPO, "PR_REPOSITORY")
    row = receipts(run, attempt, main).get(original_ref)
    need(row is not None, "UNATTESTED_HEAD")
    if transport:
        need(n.remote_head("refs/heads/" + original_ref) == row["proposal_sha"],
             "TRANSPORT_SOURCE_REF_CHANGED")
    else:
        need(head["sha"] == row["proposal_sha"], "UNATTESTED_HEAD")
    n.git("fetch", "--no-tags", "origin", "refs/pull/" + number + "/head")
    need(n.out("rev-parse", "FETCH_HEAD") == head["sha"], "PR_MOVED")
    changed = validate(row, main)
    if transport:
        verify_transport(row, head["sha"], main, changed)
    if not after_merge:
        need(pr.get("state") == "open", "PR_CLOSED")
        freshness(row, main, changed)
    else:
        need(pr.get("merged") is True and pr.get("state") == "closed", "INDEPENDENT_REVIEW")
        if approved(pr, pages("pulls/" + number + "/reviews")):
            authorization = {"kind": "independent-human-review"}
        elif lane == "conductor":
            from tools.nimb_conductor_auto_admit import verified_ci
            from tools.nimb_solo_ci_attestation import review_veto
            review_veto(pages("pulls/" + number + "/reviews"))
            verified_ci(pr)
            authorization = {"kind": "protected-conductor-ci"}
        else:
            need(lane == "research-spine" and not transport, "INDEPENDENT_REVIEW")
            from tools import nimb_solo_publication as publication
            authorization = publication.admitted_after_merge(pr, row, main)
        merged_readback(row, pr.get("merge_commit_sha") or "", main, changed)
        print("NIMB_VERIFIED_PUBLICATION " + json.dumps(authorization, sort_keys=True), flush=True)
    # Independent read-only re-observation from the ORIGINAL exact attempts.
    # No proposal code, artifacts, approval, merge or promotion authority.
    if lane == "conductor":
        from tools import nimb_evidence_attestation as attestation
        proof = attestation.attest(row, changed, main, number,
                                   lambda path: json.loads(gh(path)))
        if proof is not None:
            need(current_main() == main, "ATTESTATION_MAIN_MOVED")
            latest = api("pulls/" + number)
            need(same_pr_identity(pr, latest, after_merge=after_merge),
                 "ATTESTATION_PR_MOVED")
            if after_merge and lane != "conductor":
                need(approved(latest, pages("pulls/" + number + "/reviews")), "INDEPENDENT_REVIEW")
            print("NIMB_INDEPENDENT_OBSERVATION_ATTESTATION", json.dumps(proof, sort_keys=True), flush=True)
    if transport:
        need(n.remote_head("refs/heads/" + original_ref) == row["proposal_sha"],
             "TRANSPORT_SOURCE_REF_CHANGED")
        need(current_main() == main, "TRANSPORT_MAIN_MOVED")
        latest = api("pulls/" + number)
        need(same_pr_identity(pr, latest, after_merge=after_merge),
             "TRANSPORT_PR_MOVED")
        if after_merge and lane != "conductor":
            need(approved(latest, pages("pulls/" + number + "/reviews")),
                 "INDEPENDENT_REVIEW")
    if not after_merge:
        print("NIMB_REVIEW_SCOPE_PASS", number, head["sha"])
        return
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

def ci_run(run, attempt, event):
    """Trust GitHub run metadata, never the source workflow's code or artifacts."""
    need(n.ID.fullmatch(run) and n.ID.fullmatch(attempt), "CI_RUN_ID")
    main = current_main()
    data = api("actions/runs/" + run)
    need(str(data.get("id")) == run and str(data.get("run_attempt")) == attempt
         and data.get("path") == ".github/workflows/hereditary-contract.yml"
         and data.get("status") == "completed" and data.get("conclusion") == "success"
         and data.get("event") == event
         and (data.get("repository") or {}).get("full_name") == n.REPO
         and (data.get("head_repository") or {}).get("full_name") == n.REPO
         and n.SHA.fullmatch(data.get("head_sha", "")), "CI_SOURCE")
    if event == "push":
        need(attempt == "1" and data.get("head_branch") == "main"
             and ancestor(data["head_sha"], main), "CI_MAIN_SOURCE")
    else:
        need(event in ("pull_request", "workflow_dispatch"), "CI_EVENT")
        review_identity(data.get("head_branch", ""))
    return data


def ci_verify(run, attempt):
    data = ci_run(run, attempt, "pull_request")
    ref, head = data["head_branch"], data["head_sha"]
    prs = pages("pulls?state=open&head=" + quote("Hawkar-usls:" + ref, safe="") + "&base=main")
    matches = [p for p in prs if p.get("state") == "open"
               and (p.get("head") or {}).get("ref") == ref
               and (p.get("head") or {}).get("sha") == head]
    # Exact closed/stale head: no authority and no replay of an old PR.
    if not matches:
        print("NIMB_CI_NO_CURRENT_PROPOSAL", run, flush=True)
        return
    need(len(matches) == 1, "CI_PR_AMBIGUOUS")
    verify(str(matches[0]["number"]), False, expected_head=head)


def ci_resume(run, attempt):
    data = ci_run(run, attempt, "push")
    merge = data["head_sha"]
    # GitHub's commit association is discovery only. The full PR, reviewer,
    # source receipt, exact merge delta and main readback are checked in verify.
    prs = pages("commits/" + merge + "/pulls")
    matches = [p for p in prs if p.get("state") == "closed" and p.get("merged_at")
               and p.get("merge_commit_sha") == merge
               and ((p.get("base") or {}).get("repo") or {}).get("full_name") == n.REPO
               and (p.get("base") or {}).get("ref") == "main"
               and str((p.get("head") or {}).get("ref", "")).startswith((PREFIX, TRANSPORT_PREFIX))]
    if not matches:
        print("NIMB_CI_NO_REVIEWED_MERGE", merge, flush=True)
        return
    need(len(matches) == 1, "CI_MERGE_AMBIGUOUS")
    p = matches[0]
    verify(str(p["number"]), True, expected_head=p["head"]["sha"], expected_merge=merge)


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("propose", "verify", "ci-verify", "ci-resume"))
    p.add_argument("number")
    p.add_argument("--ci-attempt", default="")
    args = p.parse_args()
    need(os.environ.get("GITHUB_REPOSITORY") == n.REPO
         and os.environ.get("GITHUB_REF") == "refs/heads/main", "SCOPE")
    event = os.environ.get("GITHUB_EVENT_NAME")
    if args.mode == "propose":
        need(event in ("workflow_run", "workflow_dispatch"), "EVENT")
        propose(args.number)
    elif args.mode == "verify":
        # Manual recovery is read-only, never a successor dispatch.
        need(event == "workflow_dispatch", "EVENT")
        verify(args.number, False)
    else:
        need(event == "workflow_run" and os.environ.get("GITHUB_RUN_ATTEMPT") == "1", "EVENT")
        (ci_verify if args.mode == "ci-verify" else ci_resume)(args.number, args.ci_attempt)


if __name__ == "__main__":
    cli()
