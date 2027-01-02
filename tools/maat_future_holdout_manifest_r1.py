"""Independent holdout manifest validator; cannot manufacture a real sealed panel.

A manifest must be produced by an independent examiner with its own source
custody. This tool validates commitments only; no answers are read or emitted.
"""
import hashlib,json
from pathlib import Path

def sha(x):return hashlib.sha256(x).hexdigest()
def validate(manifest,training_sources,parent):
    if manifest.get("parent_checkpoint_sha256")!=parent:raise ValueError("PARENT_BIND")
    if manifest.get("custodian_role")!="INDEPENDENT_MAAT_EXAMINER":raise ValueError("INDEPENDENT_CUSTODY")
    if manifest.get("freeze_before_training") is not True:raise ValueError("FREEZE_ORDER")
    if manifest.get("answer_bytes_accessible_to_trainer") is not False:raise ValueError("ANSWER_LEAK")
    if manifest.get("answer_bytes_accessible_to_ocean") is not False:raise ValueError("OCEAN_ANSWER_LEAK")
    rows=manifest.get("source_commitments")
    if not isinstance(rows,list) or not rows:raise ValueError("NO_REAL_SOURCES")
    seen=set()
    for row in rows:
        key=(row.get("source_identity"),row.get("content_sha256"),row.get("group_id"))
        if not all(isinstance(v,str) and v for v in key):raise ValueError("SOURCE_COMMITMENT")
        if len(row["content_sha256"])!=64:raise ValueError("INVALID_SHA256")
        if key in seen:raise ValueError("DUPLICATE_SOURCE")
        seen.add(key)
    if not isinstance(training_sources,list) or not training_sources:
        raise ValueError("NO_COMPLETE_TRAINING_SOURCE_LEDGER")
    if any(x.get("membership_proven") is not True for x in training_sources):
        raise ValueError("INCOMPLETE_TRAINING_LEDGER")
    train_ids={x["source_identity"] for x in training_sources}
    train_hashes={x["content_sha256"] for x in training_sources}
    train_groups={x["group_id"] for x in training_sources}
    if any(r["source_identity"] in train_ids or r["content_sha256"] in train_hashes
           or r["group_id"] in train_groups for r in rows):
        raise ValueError("HOLDOUT_TRAIN_COLLISION")
    if manifest.get("independent_readback_verified") is not True:
        raise ValueError("NO_INDEPENDENT_READBACK")
    if manifest.get("github_run_id") is None or manifest.get("artifact_digest_sha256") is None:
        raise ValueError("MISSING_ACTIONS_PROVENANCE")
    return {"status":"MANIFEST_CONTRACT_VERIFIED_NOT_GLOBAL_ADMISSION",
            "manifest_sha256":sha(json.dumps(manifest,sort_keys=True,separators=(",",":")).encode()),
            "training_authorized":False}
