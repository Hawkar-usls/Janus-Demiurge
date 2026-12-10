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
