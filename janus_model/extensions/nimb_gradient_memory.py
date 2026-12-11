"""Bounded lossless MAAT memory staged in the original NIMB timeline ledger.
No eviction, separate run identities, no authority from compression or staging.
"""
import gzip
import io
import json
from pathlib import Path

from janus_model.extensions import living_timeline as l, native_continuity as c
from janus_model.extensions import nimb_payload_durability as d, temporal_address as t

NAME = "maat-gradient-memory.json.gz"
MAX_RAW = 17 * 1024 * 1024
MAX_PACK = 1024 * 1024
MAX_TOTAL = 4 * 1024 * 1024


def pack(record):
    raw = t.canonical(record)
    if len(raw) > MAX_RAW:
        raise ValueError("MAAT_ARCHIVE_RAW_BOUND")
    payload = gzip.compress(raw, compresslevel=6, mtime=0)
    if len(payload) > MAX_PACK:
        raise ValueError("MAAT_ARCHIVE_PACK_BOUND")
    if unpack(payload) != record:
        raise ValueError("MAAT_ARCHIVE_ROUNDTRIP")
    return payload


def unpack(payload):
    if not isinstance(payload, bytes) or not 0 < len(payload) <= MAX_PACK:
        raise ValueError("MAAT_ARCHIVE_PACK_BOUND")
    with gzip.GzipFile(fileobj=io.BytesIO(payload), mode="rb") as f:
        raw = f.read(MAX_RAW + 1)
    if not 0 < len(raw) <= MAX_RAW:
        raise ValueError("MAAT_ARCHIVE_RAW_BOUND")
    record = json.loads(raw)
    if not isinstance(record, dict) or t.canonical(record) != raw or not t.verified(record):
        raise ValueError("MAAT_ARCHIVE_DIGEST")
    return record


def stage(worktree, dest, source, brain):
    from janus_model.train_registry import maat_decode_gradient_receipt
    root = worktree / "research/living_timeline"
    run, attempt = d.check_path(root, dest).parts
    timeline = l.verify_bundle(dest)
    final = timeline["final_receipt"]
    identity, steps = final["identity_sha256"], final["step"]
    if (timeline["run"], timeline["attempt"]) != (run, attempt) or not (
            type(steps) is int and 1 <= steps <= 512 and steps == final["target"]):
        raise ValueError("MAAT_TIMELINE_SCOPE")
    if c.filehash(dest / "training.json") != timeline["resume"]["training_receipt_sha256"]:
        raise ValueError("MAAT_TRAINING_BINDING")
    training = l.read_json(dest / "training.json", 2_000_000)
    if training.get("status") not in ("PROMOTED", "REJECTED") or training.get("steps") != steps:
        raise ValueError("MAAT_TRAINING_STATUS")
    source_sha = l.read_json(brain, 4096)["head_sha"]
    if not source.is_dir() or source.is_symlink():
        return {"status": "HOLD_NO_GRADIENT_RECEIPTS", "run": run, "attempt": attempt}
    expected = {f"{i:04d}-{slot}.json.gz" for i in range(1, steps+1)
                for slot in ("preclip", "terminal")}
    if {p.name for p in source.iterdir()} != expected:
        return {"status": "HOLD_INCOMPLETE_OR_EXTRA_RECEIPTS", "run": run, "attempt": attempt}
    rows, seen, input_bytes = [], set(), 0
    for i in range(1, steps+1):
        for slot in ("preclip", "terminal"):
            path = source / f"{i:04d}-{slot}.json.gz"
            if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 17408:
                raise ValueError("MAAT_SOURCE_FILE")
            data = path.read_bytes()
            input_bytes += len(data)
            row = maat_decode_gradient_receipt(data, run=run, attempt=attempt,
                    source=source_sha, identity=identity, ordinal=i, slot=slot)
            if row["sha256"] in seen:
                raise ValueError("MAAT_DUPLICATE_RECEIPT")
            seen.add(row["sha256"])
            if slot == "terminal" and row["status"] != "STEP_COMPLETED":
                raise ValueError("MAAT_TERMINAL_TIMELINE_CONFLICT")
            rows.append(row)
    record = t.seal({"schema": "janus.nimb.maat.gradient_memory.v1",
              "run": run, "attempt": attempt, "source_sha": source_sha,
              "training_identity_sha256": identity, "timeline_sha256": timeline["sha256"],
              "training_receipt_sha256": timeline["resume"]["training_receipt_sha256"],
              "training_status": training["status"], "steps": steps,
              "unknown_preclip_count": sum(x["status"] == "UNKNOWN_OBSERVER_ERROR" for x in rows),
              "rows": rows, "authority_delta": 0, "training_authority": False,
              "promotion_authority": False})
    payload = pack(record)
    target = dest / NAME
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not target.is_file() or target.stat().st_size > MAX_PACK:
            raise ValueError("MAAT_EXISTING_BOUND")
        if unpack(target.read_bytes()) != record:
            raise ValueError("MAAT_IMMUTABLE_ARCHIVE")
        status = "ALREADY_PRESENT_VERIFIED"
    else:
        existing = list(root.glob("*/*/" + NAME))
        if any(p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_PACK for p in existing):
            raise ValueError("MAAT_LEDGER_FILE_BOUND")
        # Shared central ceiling; a bounded sub-budget, not additional capacity.
        if (sum(p.stat().st_size for p in existing) + len(payload) > MAX_TOTAL
                or d.usage(root) + len(payload) > d.BUDGET):
            return {"status": "HOLD_GRADIENT_BYTE_BUDGET", "run": run, "attempt": attempt,
                    "needed_bytes": len(payload), "central_used": d.usage(root)}
        # The isolated ledger worktree is committed by the existing native
        # workflow. Atomic write avoids publishing a partially written pack.
        c.atomic(target, payload)
        if unpack(target.read_bytes()) != record:
            raise ValueError("MAAT_ARCHIVE_WRITE_VERIFY")
        status = "STAGED_VERIFIED_NOT_REMOTE_ACK"
    return {"status": status, "run": run, "attempt": attempt,
            "archive_sha256": record["sha256"], "input_compressed_bytes": input_bytes,
            "archive_bytes": target.stat().st_size, "canonical_bytes": len(t.canonical(record)),
            "records": len(rows), "unknown_preclip_count": record["unknown_preclip_count"],
            "authority_delta": 0}
