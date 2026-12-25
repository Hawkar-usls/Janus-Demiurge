"""Read-only independent observation attestation for Conductor intake.

Trusted main verifies immutable proposal blobs against GitHub's original exact
attempt metadata; the proposal is never checked out or executed. This is NOT
a human review, novelty decision, MAAT exam, or permission to train/merge.
"""
import json
import re
from tools.beacon_external_receiver import sha
from tools import nimb_review_staging as n

ROOT = "demiurge/conductor/state/LIVE_EXPERIENCE_INTAKE_R1/"
HEX = re.compile(r"[0-9a-f]{64}\Z")
REPO = re.compile(r"Hawkar-usls/[A-Za-z0-9_.-]{1,100}\Z")
WF = re.compile(r"\.github/workflows/[A-Za-z0-9_.-]{1,120}\.ya?ml\Z")
MAX_ROOTS = 32
MAX_BLOB = 2_000_000


def need(ok, reason):
    if not ok:
        raise RuntimeError("NIMB_OBSERVATION_ATTESTATION_HOLD:" + reason)


def pairs(items):
    out = {}
    for key, value in items:
        need(key not in out, "DUPLICATE_JSON_KEY")
        out[key] = value
    return out


def blob(head, path):
    size = int(n.out("cat-file", "-s", head + ":" + path))
    need(0 < size <= MAX_BLOB, "BLOB_SIZE")
    raw = n.git("show", head + ":" + path).stdout
    need(len(raw) == size, "BLOB_SIZE_CHANGED")
    obj = json.loads(raw, object_pairs_hook=pairs)
    need(type(obj) is dict, "OBJECT")
    return obj


def sealed(obj):
    need(obj.get("sha256") == sha({k: v for k, v in obj.items() if k != "sha256"}),
         "SEAL")


def candidate(obj, root, fetch):
    sealed(obj)
    ident = obj["identity"]
    need(set(ident) == {"repository", "workflow", "run", "attempt", "head"}, "IDENTITY_FIELDS")
    repo, wf, run, attempt, head = (ident[k] for k in ("repository", "workflow", "run", "attempt", "head"))
    need(REPO.fullmatch(repo) and WF.fullmatch(wf) and type(run) is int and 0 < run < 10**20
         and type(attempt) is int and 0 < attempt <= 100
         # External source repositories may use SHA-256 Git object identities.
         # Canonical JANUS, proposal HEAD/tree and all custody checks stay SHA-1.
         and (n.SHA.fullmatch(head) or (repo != n.REPO and HEX.fullmatch(head))), "IDENTITY")
    need(obj["schema"] == "janus.live_experience.candidate.r1" and obj["root"] == root == sha(ident)
         and obj["status"] == "SOURCE_REVERIFIED__TASK_CANDIDATES_PENDING_ADMISSION"
         and all(obj.get(k) is False for k in ("authority", "training_admitted", "independent_exam", "novelty_verified"))
         and obj.get("gs_delta") == 0, "CANDIDATE_SCOPE")
    prefix = f"repos/{repo}/actions/runs/{run}/attempts/{attempt}"
    meta = fetch(prefix)
    observed = obj["run_metadata"]
    label = observed["conclusion"]
    # Diagnostic only: the original fail-closed RUN_METADATA predicate remains intact.
    comparisons = {
        "conclusion_allowed": {"expected": ["success", "failure"], "actual": label,
                               "match": label in ("success", "failure")},
        "id": {"expected": run, "actual": meta.get("id")},
        "run_attempt": {"expected": attempt, "actual": meta.get("run_attempt")},
        "path": {"expected": wf, "actual": meta.get("path")},
        "head_sha": {"expected": head, "actual": meta.get("head_sha")},
        "head_branch": {"expected": "main", "actual": meta.get("head_branch")},
        "status": {"expected": "completed", "actual": meta.get("status")},
        "conclusion": {"expected": label, "actual": meta.get("conclusion")},
        "repository": {"expected": repo, "actual": (meta.get("repository") or {}).get("full_name")},
        "head_repository": {"expected": repo, "actual": (meta.get("head_repository") or {}).get("full_name")},
        "created_at": {"expected": observed["created_at"], "actual": meta.get("created_at")},
    }
    for field, comparison in comparisons.items():
        if field != "conclusion_allowed":
            comparison["match"] = comparison["expected"] == comparison["actual"]
    if not all(comparison["match"] for comparison in comparisons.values()):
        print("NIMB_RUN_METADATA_DIAGNOSTIC " + json.dumps({
            "schema": "janus.nimb.run_metadata_diagnostic.v1",
            "source_root": root, "source_repository": repo, "source_run": run,
            "source_attempt": attempt, "checks": comparisons,
            "attestation": "HOLD", "training_authority": False,
        }, sort_keys=True), flush=True)
    need(all(comparison["match"] for comparison in comparisons.values()), "RUN_METADATA")
    packet = fetch(prefix + "/jobs?per_page=50")
    jobs = packet["jobs"]
    need(type(jobs) is list and packet["total_count"] == len(jobs) and 0 < len(jobs) <= 50,
         "JOBS_INCOMPLETE")
    expected_jobs, expected_tasks = [], []
    for job in jobs:
        if job.get("conclusion") != label:
            continue
        jid, name = job["id"], job["name"]
        need(type(jid) is int and jid > 0 and job.get("run_id") == run and job["status"] == "completed"
             and type(name) is str and type(job["steps"]) is list and 0 < len(job["steps"]) <= 100, "JOB")
        steps, numbers = [], set()
        for step in job["steps"]:
            outcome = step.get("conclusion")
            if outcome not in ("success", "failure"):
                continue
            num, sname = step["number"], step["name"]
            need(type(num) is int and num > 0 and num not in numbers
                 and type(sname) is str and step["status"] == "completed", "STEP")
            numbers.add(num)
            steps.append({"number": num, "name": sname, "outcome": outcome})
            expected_tasks.append({"task_id": sha([root, jid, num]),
                                   "input": {"repository": repo, "workflow": wf, "run": run, "attempt": attempt,
                                             "job": name, "step": sname, "step_number": num},
                                   "observed_target": outcome, "target_kind": "EXACT_RECORDED_STEP_OUTCOME"})
        expected_jobs.append({"id": jid, "name": name, "steps": steps})
    def norm(jobs):
        return sorted(({**j, "steps": sorted(j["steps"], key=lambda s: s["number"])}
                       for j in jobs), key=lambda j: j["id"])
    need(len({j["id"] for j in expected_jobs}) == len(expected_jobs)
         and norm(obj["observed_jobs"]) == norm(expected_jobs), "JOB_OBSERVATION")
    need(0 < len(expected_tasks) <= 256
         and len({t["task_id"] for t in expected_tasks}) == len(expected_tasks)
         and sorted(obj["tasks"], key=lambda t: t["task_id"]) == sorted(expected_tasks, key=lambda t: t["task_id"]),
         "TASK_OBSERVATION")
    need({t["observed_target"] for t in expected_tasks} ==
         ({"success", "failure"} if label == "failure" else {"success"}), "LABEL_COVERAGE")
    return {"root": root, "receipt": obj["sha256"], "source_identity": sha(ident),
            "step_count": len(expected_tasks), "canonical_first_attempt": repo == n.REPO and attempt == 1}


def attest(row, changed, main, number, fetch, read_blob=blob, *, canonical_recovery_only=False):
    """Exact source attestation. Recovery can archive noncanonical bytes only.

    Default review remains strict for EVERY observation. The explicitly
    separate recovery scope cannot confer attestation on excluded rows.
    """
    need(type(canonical_recovery_only) is bool, "RECOVERY_SCOPE_TYPE")
    touched = {p for p in changed if p.startswith(ROOT)}
    if row["lane"] != "conductor" or not touched:
        return None
    head, base = row["proposal_sha"], row["source_sha"]
    latest = ROOT + "latest.json"
    report = ROOT + row["run"] + "-" + row["attempt"] + ".json"
    path_re = re.compile(re.escape(ROOT) + r"candidates/([0-9a-f]{64})\.json\Z")
    candidates = {path_re.fullmatch(p)[1]: p for p in touched if path_re.fullmatch(p)}
    need(touched == {latest, report} | set(candidates.values()) and len(candidates) <= MAX_ROOTS,
         "INTAKE_SCOPE")
    queue = read_blob(head, latest)
    sealed(queue)
    need(queue == read_blob(head, report) and queue["schema"] == "janus.live_experience.intake.r1"
         and str(queue["run"]) == row["run"] and str(queue["attempt"]) == row["attempt"]
         and all(queue.get(k) is False for k in ("authority", "training_admitted", "independent_exam"))
         and queue.get("gradient_updates_new") == 0 and queue.get("gs_delta") == 0,
         "QUEUE_BIND")
    new = queue["new_roots"]
    need(type(new) is list and len(new) == len(set(new)) and set(new) == set(candidates), "ROOT_SET")
    refs = {ref["root"]: ref for ref in queue["roots"]}
    need(len(refs) == len(queue["roots"]), "DUPLICATE_ACTIVE_ROOT")
    # Proposal changes cannot edit old immutable candidate or source-run receipts.
    for p in [report, *candidates.values()]:
        need(not n.git("ls-tree", base, "--", p).stdout, "IMMUTABLE_PATH")
    evidence, archive_only = [], []
    for root, p in sorted(candidates.items()):
        obj = read_blob(head, p)
        ident = obj["identity"]
        canonical = (ident.get("repository") == n.REPO and
                     type(ident.get("attempt")) is int and ident["attempt"] == 1)
        excluded = canonical_recovery_only and not canonical
        if excluded:
            # Verify custody of the source bytes, not the external observation
            # or its labels. No API tolerance, no candidate admission.
            sealed(obj)
            need(obj["schema"] == "janus.live_experience.candidate.r1"
                 and obj["root"] == root == sha(ident)
                 and all(obj.get(k) is False for k in ("authority", "training_admitted", "independent_exam", "novelty_verified"))
                 and obj.get("gs_delta") == 0
                 and type(obj["tasks"]) is list and 0 < len(obj["tasks"]) <= 256,
                 "ARCHIVE_ONLY_CUSTODY")
            result = {"root":root,"receipt":obj["sha256"],"step_count":len(obj["tasks"]),
                      "source_identity":sha(ident),"independently_attested":False,
                      "canonical_first_attempt":False,
                      "reason":"NONCANONICAL_OR_RETRY_ARCHIVE_ONLY"}
        else:
            result = candidate(obj, root, fetch)
        if root in refs:
            ref = refs[root]
            need(ref["receipt_sha256"] == obj["sha256"] and ref["tasks"] == result["step_count"]
                 and ref["repository"] == obj["identity"]["repository"] and ref["run"] == obj["identity"]["run"],
                 "ACTIVE_ROOT_BIND")
        (archive_only if excluded else evidence).append(result)
    record = {"schema": "janus.nimb.observation_attestation.v1",
              "scope": ("EXACT_CANONICAL_FIRST_ATTEMPT_INTAKE_OBSERVATIONS_ONLY" if canonical_recovery_only
                        else "EXACT_NEW_INTAKE_OBSERVATIONS_ONLY"), "pr": number,
              "head": head, "tree": row["tree_sha"], "source": base, "main_observed": main,
              "source_run": row["run"], "source_attempt": row["attempt"],
              "queue": queue["sha256"], "evidence": evidence,
              "training_authority": False, "merge_authority": False, "human_review": False,
              "independent_exam": False, "novelty_proven": False}
    if canonical_recovery_only:
        record["archive_only"] = archive_only
    return {**record, "sha256": sha(record)}
