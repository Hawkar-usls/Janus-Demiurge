"""Read-only binding of real R32/R35 and AURA records to Cortex R1.

No probability is inferred from a score, prediction, or advisory record.
Without independently calibrated likelihoods the cortex MUST abstain.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from tools.aura_akinator_markov_cortex import propose

def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()

def inspect(r32: Path, r35: Path, aura: Path) -> dict:
    paths = {"r32": Path(r32), "r35": Path(r35), "aura": Path(aura)}
    records = {}
    provenance = {}
    for name, path in paths.items():
        raw = path.read_bytes()
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("record must be object: " + name)
        provenance[name] = {"sha256": _sha_bytes(raw), "bytes": len(raw)}
        records[name] = obj
    q, c, a = records["r32"], records["r35"], records["aura"]
    # Refuse cross-parent / cross-question joins rather than silently blending.
    if q.get("authority") is not False or c.get("authority") is not False:
        raise ValueError("non-advisory native receipt")
    if not isinstance(q.get("sha256"), str) or len(q["sha256"]) != 64:
        raise ValueError("R32 receipt identity missing")
    if c.get("question_sha256") != q["sha256"]:
        raise ValueError("R35 question binding mismatch")
    if c.get("question_run") != q.get("run"):
        raise ValueError("R35 run mismatch")
    if c.get("parent") != q.get("parent"):
        raise ValueError("parent mismatch")
    if a.get("project") != "AURA Oracle" or a.get("maturity") != "ACTIVE_PROTOTYPE":
        raise ValueError("AURA source identity mismatch")
    # External project status is not live AURA forecast evidence.
    return {"schema": "janus.aura_akinator_markov.shadow_binding.r1",
            "status": "HOLD_UNCALIBRATED_LIKELIHOODS",
            "source_sha256": provenance,
            "question_type": q.get("selected"),
            "parent": c["parent"],
            "aura_scope": "CAPABILITY_METADATA_ONLY",
            "training_authorized": False,
            "allocation_authorized": False,
            "evidence_authority": False}

def evaluate_without_training(binding: dict) -> dict:
    if binding["status"] != "HOLD_UNCALIBRATED_LIKELIHOODS":
        raise ValueError("unrecognized binding status")
    # Never manufacture posterior likelihoods from historical selection scores.
    return {"status": "ABSTAIN_NO_CALIBRATED_TRANSITIONS",
            "candidate": None, "baseline": "EXISTING_R32_R35",
            "new_gradient_updates": 0, "training_authorized": False,
            "allocation_authorized": False}
