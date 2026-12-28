"""R1 read-only keyed retrieval experiment over already verified HRain memory rows.

A key is an exact source path, not an authority token or a neural state change.
Only selection among the previously ranked, pinned HRain rows is allowed.
"""
from __future__ import annotations

import hashlib
from janus_model.hrain_memory_cortex import MemoryHold, safe_path, verify_envelope


def select_keyed_rows(context: dict, key: str | None = None, *, limit: int = 4) -> dict:
    """Select within an authenticated HRain envelope; never hydrate or trust claims."""
    rows = verify_envelope(context)
    if type(limit) is not int or not 1 <= limit <= 12:
        raise MemoryHold("KEYED_LIMIT_HOLD")
    if key is None:
        selected = rows[:limit]
        outcome = "UNKEYED"
    else:
        path = safe_path(key)
        selected = [r for r in rows if isinstance(r, dict) and r.get("path") == path]
        if len(selected) > 1:
            raise MemoryHold("DUPLICATE_KEYED_SOURCE_HOLD")
        selected = selected[:limit]
        outcome = "KEY_MATCH" if selected else "KEY_NOT_FOUND"
    return {
        "schema": "janus.native.keyed_memory_access.r1",
        "status": outcome,
        "query_sha256": hashlib.sha256(context["query"].encode("utf-8")).hexdigest(),
        "context_hash": context["context_hash"],
        "source_commit": context["source_commit"],
        "selected_paths": [r["path"] for r in selected],
        "selected_count": len(selected),
        "source_claims_verified": False,
        "model_inference_executed": False,
        "training_authority": False,
        "promotion_authority": False,
        "gradient_updates": 0,
    }
