"""Offline EGO shadow-diagnostic intake. This module has no dispatch path."""
import builtins
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import threading
import types

from tools.key_external_ai_egress import prepare_engineering_advice

EGO_COMMIT = "e72e7bcfc6978334b7df1a8b2e3d05aba759a200"
EGO_BLOBS = {
    "critic.py": "940d3cbae91a11a7d59a01aa8113df81740c8e90",
    "journal.py": "68607256097a0891b62089986c7f56da82a33d84",
    "living.py": "b738bed586f688f860de9a5aa065cebf183cb74c",
}
BASELINE_BLOB = "05490689e07e0d8bbc9f396816050dda0142ff13"
SCOPE = ("janus_model/train_registry.py",)
HEX64 = re.compile(r"[0-9a-f]{64}")
SHA = re.compile(r"[0-9a-f]{40}")
_IMPORT_LOCK = threading.Lock()
_TABLE = ("CREATE TABLE hold_receipts "
          "(cycle TEXT PRIMARY KEY, diagnostic_id TEXT UNIQUE NOT NULL, "
          "receipt TEXT NOT NULL)")


def _blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def _git_bytes(root, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    return subprocess.check_output(
        ["git", "-C", str(root), *args], env=env, stderr=subprocess.PIPE
    )


def _git(root, *args):
    return _git_bytes(root, *args).decode().strip()


def _load_ego(directory, root):
    directory = Path(directory).resolve(strict=True)
    blobs = {}
    for name, expected in EGO_BLOBS.items():
        data = (directory / name).read_bytes()
        if _blob(data) != expected:
            raise ValueError("EGO_SOURCE_PIN")
        blobs[name] = data
    if _blob((directory / "founding_review.json").read_bytes()) != BASELINE_BLOB:
        raise ValueError("EGO_BASELINE_PIN")

    modules = {}
    def pinned_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in modules:
            return modules[name]
        return builtins.__import__(name, globals, locals, fromlist, level)
    for name in ("critic", "journal", "living"):
        module = types.ModuleType(name)
        module.__file__ = str(directory / (name + ".py"))
        module.__dict__["__builtins__"] = dict(vars(builtins), __import__=pinned_import)
        exec(compile(blobs[name + ".py"], module.__file__, "exec"), module.__dict__)
        modules[name] = module
    modules["journal"].REPO_ROOT = root
    modules["journal"].git = modules["living"].git = lambda *args: _git_bytes(root, *args)
    return modules["journal"], modules["living"]


def intake(*, ego_directory, repository, journal_path, journal_seal, target_sha,
           proposal_id, paths, database, previous_journal_path=None, previous_journal_seal=None):
    """Write one locally durable HOLD record, never a provider request or assignment."""
    root = Path(repository).resolve(strict=True)
    journal_path = Path(journal_path)
    database = Path(database)
    if journal_path.is_symlink() or database.is_symlink():
        raise ValueError("SYMLINK_DENIED")
    if (not isinstance(journal_seal, str) or not HEX64.fullmatch(journal_seal)
            or not isinstance(proposal_id, str) or not HEX64.fullmatch(proposal_id)
            or not isinstance(target_sha, str) or not SHA.fullmatch(target_sha)):
        raise ValueError("EXACT_ID_REQUIRED")
    if not isinstance(paths, (tuple, list)) or tuple(paths) != SCOPE:
        raise ValueError("UNSCOPED_PROPOSAL")
    if previous_journal_path is None or not isinstance(previous_journal_seal, str) or not HEX64.fullmatch(previous_journal_seal):
        raise ValueError("PREDECESSOR_PIN_REQUIRED")
    previous_path = Path(previous_journal_path)
    if previous_path.is_symlink() or previous_path.resolve() == journal_path.resolve():
        raise ValueError("PREDECESSOR_PATH")
    if (_git(root, "rev-parse", "--show-toplevel") != str(root)
            or _git(root, "rev-parse", "--is-shallow-repository") != "false"
            or _git(root, "rev-parse", "HEAD") != target_sha):
        raise ValueError("STALE_OR_INCOMPLETE_HISTORY")
    _git(root, "cat-file", "-e", target_sha + ":" + SCOPE[0])

    with _IMPORT_LOCK:
        journal, living = _load_ego(ego_directory, root)
        with journal.locked(journal_path):
            if not journal_path.is_file() or journal_path.stat().st_size > journal.MAX_BYTES:
                raise ValueError("JOURNAL_MISSING_OR_OVERSIZE")
            if not previous_path.is_file() or previous_path.stat().st_size > journal.MAX_BYTES:
                raise ValueError("PREDECESSOR_MISSING_OR_OVERSIZE")
            previous = journal.strict_json(previous_path.read_bytes())
            current = journal.strict_json(journal_path.read_bytes())
            if (current["seal"] != journal_seal or current["cursor"] != target_sha
                    or current.get("catch_up", {}).get("complete") is not True
                    or current["catch_up"].get("target") != target_sha):
                raise ValueError("STALE_JOURNAL")
            handoff = living.prepare_dormammu_handoff(
                previous, current, expected_parent_seal=previous_journal_seal,
                expected_current_seal=journal_seal, expected_target=target_sha)
            found = [row for row in handoff["queue"] if row["id"] == proposal_id]
            if len(found) != 1:
                raise ValueError("UNVERIFIED_DIAGNOSTIC")
            proposal = found[0]
            if (proposal["finding"] != "REJECTED_CANDIDATE_LOSS_INCREASE_NOT_DEPLOYED_REGRESSION"
                    or proposal["status"] != "PROPOSED_DIAGNOSTIC"
                    or proposal["dispatch_authority"] is not False
                    or proposal["training_authority"] is not False
                    or not current["records"]):
                raise ValueError("DIAGNOSTIC_AUTHORITY")
            review = current["records"][-1]["shadow"]
            if not isinstance(review.get("parent_review_sha256"), str) or not HEX64.fullmatch(
                    review["parent_review_sha256"]):
                raise ValueError("PRIOR_REVIEW_MISSING")
            request = {
                "schema": "janus.conductor.ego.dormammu.request.v1",
                "cycle": "001",
                "diagnostic_id": proposal_id,
                "target_sha": target_sha,
                "journal_seal": journal_seal,
                "parent_journal_seal": previous_journal_seal,
                "handoff_seal": handoff["seal"],
                "journal_generation": handoff["generation"],
                "prior_review_sha256": review["parent_review_sha256"],
                "current_review_sha256": review["review_sha256"],
                "source_commit": proposal["source_commit"],
                "receipt_blob": proposal["receipt_blob"],
                "receipt_path": proposal["receipt_path"],
                "metrics": proposal["metrics"],
                "finding": proposal["finding"],
                "severity": "UNKNOWN",
                "expected_benefit": "UNKNOWN",
                "scope": list(SCOPE),
                "scope_status": "PROPOSED_NOT_ADMITTED",
                "acceptance": proposal["acceptance"],
                "frozen_regressions": {
                    "requirements": "No protected item loss; frozen critic, policy, rubric, tests and evidence must remain unchanged.",
                    "status": "NOT_YET_VERIFIED",
                },
                "reproduction": "Inspect the Git receipt at source_commit:receipt_path and compare incumbent and rejected candidate losses.",
                "author_provenance": "PINNED_EGO_SHADOW_CODE_NOT_AUTHENTICATED_NATIVE_AUTHORSHIP",
                "ego_source_commit": EGO_COMMIT,
                "authority": False,
            }
            identity = {key: request[key] for key in
                        ("diagnostic_id", "target_sha", "current_review_sha256", "scope")}
            request["repair_id"] = hashlib.sha256(json.dumps(
                identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            preflight = prepare_engineering_advice("RUBICON", "dormammu-001", request)
            if (preflight.get("status") != "HOLD_BILLING_ROWAN"
                    or preflight.get("execution_authority") is not False
                    or preflight.get("provider_calls") != 0):
                raise ValueError("KEY_REFUSAL_REQUIRED")
            receipt = {
                "schema": "janus.conductor.ego.dormammu.hold.v1",
                "request": request,
                "key_preflight": preflight,
                "status": "HOLD_BILLING_ROWAN_AND_UNAUTHENTICATED_NATIVE_AUTHORSHIP",
                "provider_calls": 0,
                "dispatch_calls": 0,
                "independent_custody": "HOLD",
                "ego_tears": "LOCKED",
                "journal_trust": "LOCAL_SEAL_NOT_INDEPENDENT_CUSTODY",
                "nimb_custody": "HOLD_TRUSTED_READBACK_NOT_CONFIGURED",
                "inquiry": "HOLD_ORIGINAL_AKINATOR_INTERFACE_NOT_ADMITTED",
            }
            raw = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if _git(root, "rev-parse", "HEAD") != target_sha:
                raise ValueError("STALE_TARGET")
            with sqlite3.connect(database, timeout=5) as db:
                db.execute("BEGIN IMMEDIATE")
                objects = db.execute("SELECT type, name, sql FROM sqlite_master "
                                     "WHERE name NOT LIKE 'sqlite_%'").fetchall()
                if not objects:
                    db.execute(_TABLE)
                elif objects != [("table", "hold_receipts", _TABLE)]:
                    raise ValueError("OUTBOX_SCHEMA")
                try:
                    db.execute("INSERT INTO hold_receipts VALUES (?, ?, ?)",
                               ("001", proposal_id, raw))
                except sqlite3.IntegrityError as exc:
                    raise ValueError("DUPLICATE_OR_CYCLE_CAP") from exc
            return receipt


def verify_hold_feedback(*, ego_directory, repository, journal_path,
                         previous_journal_path, expected_parent_seal,
                         expected_current_seal, expected_target,
                         expected_request, database):
    """Read back and verify the real HOLD against original EGO and central KEY.

    This read-only function validates local evidence, not native authorship,
    remote custody, a repair or authorization. A HOLD remains an open defect.
    """
    root = Path(repository).resolve(strict=True)
    database = Path(database)
    paths = [Path(journal_path), Path(previous_journal_path), database]
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise ValueError("FEEDBACK_PATH")
    if database.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("FEEDBACK_DATABASE_BOUND")
    if (not isinstance(expected_request, dict)
            or not isinstance(expected_request.get("diagnostic_id"), str)
            or not HEX64.fullmatch(expected_request["diagnostic_id"])
            or not isinstance(expected_target, str)
            or not SHA.fullmatch(expected_target)
            or _git(root, "rev-parse", "HEAD") != expected_target):
        raise ValueError("FEEDBACK_TARGET")
    diagnostic = expected_request["diagnostic_id"]
    with _IMPORT_LOCK:
        j, living = _load_ego(ego_directory, root)
        with j.locked(paths[0]):
            if any(p.stat().st_size > j.MAX_BYTES for p in paths[:2]):
                raise ValueError("FEEDBACK_JOURNAL_BOUND")
            current = j.strict_json(paths[0].read_bytes())
            previous = j.strict_json(paths[1].read_bytes())
            handoff = living.prepare_dormammu_handoff(
                previous, current, expected_parent_seal=expected_parent_seal,
                expected_current_seal=expected_current_seal,
                expected_target=expected_target)
            found = [q for q in handoff["queue"] if q["id"] == diagnostic]
            if len(found) != 1:
                raise ValueError("FEEDBACK_UNKNOWN_DIAGNOSTIC")
            q = found[0]
            review = current["records"][-1]["shadow"]
            bindings = {
                "target_sha": expected_target, "journal_seal": expected_current_seal,
                "parent_journal_seal": expected_parent_seal,
                "handoff_seal": handoff["seal"], "journal_generation": handoff["generation"],
                "source_commit": q["source_commit"], "receipt_blob": q["receipt_blob"],
                "receipt_path": q["receipt_path"], "metrics": q["metrics"],
                "finding": q["finding"], "scope": list(SCOPE),
                "current_review_sha256": review["review_sha256"],
                "prior_review_sha256": review["parent_review_sha256"],
                "ego_source_commit": EGO_COMMIT, "authority": False,
            }
            if any(expected_request.get(k) != v for k, v in bindings.items()):
                raise ValueError("FEEDBACK_REQUEST_BINDING")
            identity = {k: expected_request[k] for k in
                        ("diagnostic_id", "target_sha", "current_review_sha256", "scope")}
            repair_id = hashlib.sha256(json.dumps(
                identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            if expected_request.get("repair_id") != repair_id:
                raise ValueError("FEEDBACK_REPAIR_ID")
            with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
                objects = db.execute("SELECT type, name, sql FROM sqlite_master "
                                     "WHERE name NOT LIKE 'sqlite_%'").fetchall()
                if objects != [("table", "hold_receipts", _TABLE)]:
                    raise ValueError("FEEDBACK_SCHEMA")
                rows = db.execute("SELECT cycle, receipt FROM hold_receipts WHERE diagnostic_id=?",
                                  (diagnostic,)).fetchall()
            if len(rows) != 1 or rows[0][0] != "001":
                raise ValueError("FEEDBACK_RECEIPT_MISSING")
            raw = rows[0][1]
            if not isinstance(raw, str) or len(raw.encode()) > 180000:
                raise ValueError("FEEDBACK_RECEIPT_BOUND")
            persisted = j.strict_json(raw)
            expected_key = prepare_engineering_advice("RUBICON", "dormammu-001", expected_request)
            if (expected_key.get("execution_authority") is not False
                    or expected_key.get("provider_calls") != 0
                    or expected_key.get("paid_budget") != 0
                    or expected_key.get("status") != "HOLD_BILLING_ROWAN"):
                raise ValueError("FEEDBACK_KEY_NOT_HOLD")
            expected_receipt = {
                "schema": "janus.conductor.ego.dormammu.hold.v1",
                "request": expected_request, "key_preflight": expected_key,
                "status": "HOLD_BILLING_ROWAN_AND_UNAUTHENTICATED_NATIVE_AUTHORSHIP",
                "provider_calls": 0, "dispatch_calls": 0,
                "independent_custody": "HOLD", "ego_tears": "LOCKED",
                "journal_trust": "LOCAL_SEAL_NOT_INDEPENDENT_CUSTODY",
                "nimb_custody": "HOLD_TRUSTED_READBACK_NOT_CONFIGURED",
                "inquiry": "HOLD_ORIGINAL_AKINATOR_INTERFACE_NOT_ADMITTED",
            }
            if persisted != expected_receipt:
                raise ValueError("FEEDBACK_RECEIPT_MISMATCH")
            if _git(root, "rev-parse", "HEAD") != expected_target:
                raise ValueError("FEEDBACK_STALE_TARGET")
            result = {
                "schema": "janus.dormammu.hold_feedback.v1",
                "target_sha": expected_target, "diagnostic_id": diagnostic,
                "repair_id": repair_id, "handoff_seal": handoff["seal"],
                "receipt_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                "status": "VERIFIED_LOCAL_HOLD__DIAGNOSTIC_REMAINS_OPEN",
                "repair_verified": False, "native_authorship": False,
                "independent_custody": False, "provider_calls": 0,
                "dispatch_calls": 0, "training_authority": False,
                "gs_delta": 0, "ego_tears": "LOCKED",
            }
            result["feedback_sha256"] = hashlib.sha256(json.dumps(
                result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            return result


def observe_homeostasis(read, run_id, *, fallback_receipt=None, ref="refs/heads/main", expected_head=None, expected_attempt=None):
    """Existing CONDUCTOR's read-only status check; never restart by dispatching.
    Native fallback means using admitted local diagnostic work, not authorizing
    an arbitrary patch. Unavailable evidence is not completion.
    """
    from tools.beacon_external_receiver import check, seal
    if not isinstance(run_id, str) or not re.fullmatch(r"[0-9]{1,20}", run_id):
        raise ValueError("CONDUCTOR_RUN_ID")
    repo = "Hawkar-usls/Janus-Demiurge"
    head = None
    workflow = "janus-demiurge-conductor.yml"
    active, completed = [], []
    observation = "UNKNOWN"
    observed_run_head = None
    if (ref == "refs/heads/main" and isinstance(expected_head, str) and SHA.fullmatch(expected_head)
            and type(expected_attempt) is int and expected_attempt > 0):
        row = read("repos/" + repo + "/actions/runs/" + run_id)
        if (isinstance(row, dict)
                and row.get("path") == ".github/workflows/" + workflow
                and isinstance(row.get("repository"), dict)
                and row["repository"].get("full_name") == repo
                and isinstance(row.get("head_repository"), dict)
                and row["head_repository"].get("full_name") == repo
                and type(row.get("id")) is int and row["id"] > 0
                and type(row.get("run_attempt")) is int and row["run_attempt"] > 0
                and isinstance(row.get("head_branch"), str)
                and isinstance(row.get("event"), str)
                and isinstance(row.get("head_sha"), str) and SHA.fullmatch(row["head_sha"])):
            if (str(row["id"]) != run_id or row["run_attempt"] != expected_attempt
                    or row["head_sha"] != expected_head or row.get("head_branch") != "main"
                    or row.get("event") not in ("push", "schedule", "workflow_dispatch")):
                observation = "STALE"
            elif row.get("status") == "in_progress":
                observed_run_head = row["head_sha"]
                observation = "CURRENT"
                active.append(row["id"])
            elif row.get("status") in ("queued", "requested", "waiting", "pending"):
                observed_run_head = row["head_sha"]
                observation = "QUEUED"
                active.append(row["id"])
            elif row.get("status") == "completed":
                observed_run_head = row["head_sha"]
                observation = "COMPLETED"
                outcome = row.get("conclusion")
                completed.append({"id":row["id"],"conclusion":outcome if outcome in
                                  ("success","failure","cancelled","action_required","skipped","timed_out","neutral","stale") else "UNKNOWN"})
    elif ref == "refs/pull/1157/merge":
        pr = read("repos/" + repo + "/pulls/1157")
        if isinstance(pr, dict) and pr.get("number") == 1157:
            h = pr.get("head") or {}
            b = pr.get("base") or {}
            if (isinstance(h, dict) and isinstance(b, dict)
                    and isinstance(h.get("repo"), dict) and isinstance(b.get("repo"), dict)
                    and h["repo"].get("full_name") == repo
                    and b["repo"].get("full_name") == repo
                    and isinstance(h.get("sha"), str) and SHA.fullmatch(h["sha"])):
                head = h["sha"]
    if head:
        response = read("repos/" + repo + "/actions/workflows/" + workflow +
                        "/runs?head_sha=" + head + "&per_page=10")
        if isinstance(response, dict) and isinstance(response.get("workflow_runs"), list):
            observation = "OBSERVED"
            for row in response["workflow_runs"][:10]:
                if (not isinstance(row, dict) or row.get("head_sha") != head
                        or row.get("path") != ".github/workflows/" + workflow
                        or type(row.get("id")) is not int or row["id"] <= 0):
                    continue
                if row.get("status") in ("queued","in_progress","requested","waiting","pending"):
                    active.append(row["id"])
                elif row.get("status") == "completed":
                    outcome = row.get("conclusion")
                    item = {"id":row["id"],"conclusion":outcome if outcome in
                            ("success","failure","cancelled","action_required","skipped","timed_out","neutral","stale") else "UNKNOWN"}
                    if item not in completed:
                        completed.append(item)
    plan = prepare_engineering_advice("RUBICON", "dormammu-homeostasis-" + run_id,
                                     {"observed_pr":1157 if ref == "refs/pull/1157/merge" else None,
                                      "head":observed_run_head or head,"purpose":"READ_ONLY_RECOVERY_CHECK"})
    if plan.get("execution_authority") is not False or plan.get("provider_calls") != 0:
        raise ValueError("UNEXPECTED_KEY_AUTHORITY")
    local = {"status":"HOLD_CURRENT_NATIVE_INTAKE_NOT_OBSERVED"}
    if isinstance(fallback_receipt, dict):
        try:
            check(fallback_receipt)
            if (fallback_receipt.get("schema") != "janus.rubicon.organic_failure.r13c.v1"
                    or fallback_receipt.get("run_id") != run_id
                    # Legacy intake does not bind attempt; retries cannot claim freshness.
                    or (ref == "refs/heads/main" and (expected_attempt != 1 or observation not in ("CURRENT", "COMPLETED", "QUEUED")))
                    or fallback_receipt.get("production_authority") is not False
                    or fallback_receipt.get("provider_calls") != 0):
                raise ValueError("NATIVE_RECEIPT_SCOPE")
            local = {"status":"CURRENT_NATIVE_DIAGNOSTIC_INTAKE_OBSERVED",
                     "receipt_sha256":fallback_receipt["sha256"],
                     "selected_count":fallback_receipt.get("selected_count"),
                     "target_specific_repair_verified":False}
        except (ValueError, TypeError, KeyError):
            local = {"status":"HOLD_NATIVE_RECEIPT_INVALID_OR_STALE"}
    return seal({"schema":"janus.dormammu.conductor_homeostasis.v1",
                 "run_id":run_id,"run_attempt":expected_attempt,"observed_pr_head":head,"observed_run_head":observed_run_head,"workflow_observation":observation,
                 "active_run_ids":sorted(set(active)),"completed_runs":completed,
                 "key_status":plan["status"],"key_request_sha256":plan["payload_sha256"],
                 "status":"HOLD_FULL_REPAIR_NOT_ATTESTED",
                 "recovery":"OBSERVE_ACTIVE_NO_DUPLICATE" if active else "RECHECK_NATIVE_DIAGNOSTIC_ON_EXISTING_CONDUCTOR",
                 "fallback_route":["RUBICON","MonkeyPatcher","AUTODIDACT"],
                 "native_fallback":local,"provider_calls":0,"dispatch_calls":0,
                 "execution_authority":False,"production_authority":False,
                 "gs_delta":0,"ego_tears":"LOCKED"})


def homeostasis_cli():
    import sys
    from tools.conductor_organism_observation import gh_read
    from tools.beacon_external_receiver import check
    if len(sys.argv) != 2 or sys.argv[1] != "--homeostasis":
        raise SystemExit("use --homeostasis")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if os.environ.get("GITHUB_REPOSITORY") != "Hawkar-usls/Janus-Demiurge":
        raise SystemExit("REPOSITORY_SCOPE")
    path = Path("demiurge/conductor/state/RUBICON_ORGANIC_FAILURE_R13C.json")
    receipt = None
    if path.is_file() and not path.is_symlink() and path.stat().st_size <= 2_000_000:
        try:
            receipt = json.loads(path.read_bytes())
        except (ValueError, OSError):
            pass
    result = observe_homeostasis(gh_read, run_id, fallback_receipt=receipt,
                                 ref=os.environ.get("GITHUB_REF", ""), expected_head=os.environ.get("GITHUB_SHA", ""),
                                 expected_attempt=int(os.environ["GITHUB_RUN_ATTEMPT"]) if re.fullmatch(r"[1-9][0-9]{0,9}", os.environ.get("GITHUB_RUN_ATTEMPT", "")) else None)
    check(result)
    out = Path("runtime/DORMAMMU_HOMEOSTASIS.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, sort_keys=True) + "\n")
    print("DORMAMMU_HOMEOSTASIS", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    homeostasis_cli()
