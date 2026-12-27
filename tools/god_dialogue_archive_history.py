"""Independently recover a strict Native Reflection's exact prior journal.

Only GitHub Actions evidence and the public Meta Registry are read. No writes
outside the isolated archive output; this grants no training/promotion.
"""
import base64
import json
import re
import subprocess
from pathlib import Path

from janus_model.god_dialogue_continuity import load_history

META = "https://github.com/Hawkar-usls/janus-meta-registry.git"
RAW_PATH = "EYE/generated/GOD_DIALOGUES/reflection-raw"
SHA40 = re.compile(r"[0-9a-f]{40}")
RAW_NAME = re.compile(r"[0-9]{6}-jnr-[0-9a-f]{24}\.json")
STRICT_GUARD = "Validate explicit strict reflection request before any side effects"
STRICT_SUCCEEDED = {
    STRICT_GUARD, "Read held reflection history through verified journal consumer",
    "Native checkpoint acceptance gate", "Run JANUS from its own weights with modular organs and self memory",
    "Independently screen native text for truncated or low-signal output",
    "Create bounded reflection JSON proposal", "Upload native run evidence",
}
STRICT_SKIPPED = {
    "Organic R1.1 independent archive consumer", "Persist separate organic attestation receipt",
    "Build EYE-firewalled neural corpus", "Admit verified Meta Registry memory to existing neural corpus",
    "Restore original AUTODIDACT method-memory implementation",
    "R65G bounded matched native research after positive agent and plan admission",
    "R6.5C protected exploration under production method HOLD",
    "R65D reserve bounded native dose before any gradient", "Train native candidate",
    "R3.11I reserve one bounded audit before any gradient", "R3.11I measure bounded rejected option without promotion",
    "Promote or reject candidate and persist lineage state", "Persist training lineage before downstream cognition",
    "Build bounded repair candidate set", "Native bounded repair decision",
    "Read optional independently admitted HELIOS adapter", "Persist model-owned downstream reflection and decisions",
    "Persist independent temporal observation ledger", "R3.11I persist anticipatory and counterfactual witnesses including HOLD",
}

def strict_history_receipt(binding, jobs):
    native = [j for j in jobs["jobs"] if j.get("name") == "native"]
    if len(native) != 1:
        raise ValueError("ARCHIVE_NATIVE_JOB_IDENTITY_INVALID")
    job = native[0]
    present = "strict_history_readback_base64" in binding or "strict_prompt_receipt_base64" in binding
    guards = [s.get("conclusion") for s in job["steps"] if s["name"] == STRICT_GUARD]
    if guards in ([], ["skipped"]) and not present:
        # Only the already archived historical root can be replayed in this lane.
        if binding.get("source_run_id") != "51958034145":
            raise ValueError("ARCHIVE_LEGACY_SOURCE_NOT_ALLOWED")
        return None  # Historical canary only, never pretend continuation.
    steps = {}
    for step in job["steps"]:
        name = step["name"]
        if name in steps:
            raise ValueError("ARCHIVE_DUPLICATE_JOB_STEP")
        steps[name] = step.get("conclusion")
    guard = steps.get(STRICT_GUARD)
    if (guard != "success" or not all(k in binding for k in ("strict_history_readback_base64", "strict_prompt_receipt_base64"))
            or job.get("conclusion") != "success"
            or any(steps.get(n) != "success" for n in STRICT_SUCCEEDED)
            or any(steps.get(n) != "skipped" for n in STRICT_SKIPPED)):
        raise ValueError("ARCHIVE_STRICT_EXECUTION_NOT_PROVEN")
    receipt = json.loads(base64.b64decode(binding["strict_history_readback_base64"], validate=True))
    if (not SHA40.fullmatch(str(receipt.get("registry_head", "")))
            or receipt.get("status") != "VERIFIED_HISTORY_READBACK"
            or receipt.get("schema") != "janus.god_dialogue.archive_readback.v1"
            or type(receipt.get("records")) is not int or receipt["records"] < 1
            or receipt.get("raw_text_in_prompt") is not False
            or receipt.get("eligible_for_training") is not False):
        raise ValueError("ARCHIVE_HISTORY_RECEIPT_INVALID")
    return receipt

def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, stdout=subprocess.PIPE).stdout

def seed_from_git(repo, receipt, target):
    """Read exact retained Git bytes; HOLD if the authoritative journal moved."""
    pinned = receipt["registry_head"]
    if not SHA40.fullmatch(pinned):
        raise ValueError("ARCHIVE_PIN_INVALID")
    current = git(repo, "rev-parse", "HEAD").decode().strip()
    if not SHA40.fullmatch(current) or git(repo, "cat-file", "-t", pinned).strip() != b"commit":
        raise ValueError("ARCHIVE_GIT_IDENTITY_INVALID")
    tree = git(repo, "rev-parse", pinned + ":" + RAW_PATH).decode().strip()
    current_tree = git(repo, "rev-parse", current + ":" + RAW_PATH).decode().strip()
    if tree != current_tree:
        raise ValueError("ARCHIVE_HISTORY_MOVED")
    if not SHA40.fullmatch(tree) or git(repo, "cat-file", "-t", tree).strip() != b"tree":
        raise ValueError("ARCHIVE_HISTORY_TREE_INVALID")
    target.mkdir(parents=True, exist_ok=False)
    for entry in git(repo, "ls-tree", "-z", tree).split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, kind, blob = meta.decode("ascii").split(" ")
        filename = name.decode("ascii")
        if mode != "100644" or kind != "blob" or not RAW_NAME.fullmatch(filename) or not SHA40.fullmatch(blob):
            raise ValueError("ARCHIVE_INVALID_HISTORY_ENTRY")
        with (target / filename).open("xb") as handle:
            handle.write(git(repo, "cat-file", "blob", blob))
    history = load_history(target)
    if (len(history) != receipt["records"] or not history
            or history[-1]["record_sha256"] != receipt.get("record_sha256")
            or history[-1]["quality"]["status"] != receipt.get("last_quality_status")):
        raise ValueError("ARCHIVE_PINNED_HISTORY_RECEIPT_MISMATCH")
    return {"schema":"janus.god_dialogue.independent_archive_history.v1",
            "status":"VERIFIED_PINNED_HISTORY_SEEDED", "registry_head":pinned,
            "observed_main_head":current, "prior_raw_tree":tree,
            "prior_records":len(history), "prior_record_sha256":history[-1]["record_sha256"],
            "training_allowed":False, "promotion_allowed":False}

def seed_strict_history(binding, jobs, target, repo):
    receipt = strict_history_receipt(binding, jobs)
    if receipt is None:
        return None
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout",
                    "--branch", "main", META, str(repo)], check=True)
    if git(repo, "rev-parse", "HEAD").decode().strip() != receipt["registry_head"]:
        git(repo, "fetch", "--depth", "1", "--no-tags", "origin", receipt["registry_head"])
    return seed_from_git(repo, receipt, target)
