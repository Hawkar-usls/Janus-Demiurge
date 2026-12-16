"""Reserve exact candidate custody for the preregistered G67 protocol.

The original research archive quota has historical occupants. This single
protocol-bound slot reserves an input, NOT the first eligible COMPLETED
candidate decision, any exam PASS, or production promotion. The current
native writer already persists the organic-continuity namespace atomically.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from janus_model.extensions import generation67_proof as g67
from janus_model.extensions import native_continuity as continuity
from janus_model.extensions import native_portable as portable

DEST = Path("janus_model/state/organic-continuity/g67-custody") / g67.PROTOCOL_BLOB / "reserved-input"
RUNTIME = Path("runtime")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return continuity.filehash(path)


def local_input_eligible(plan, receipt, proof, run, attempt):
    baseline = plan["baseline"]
    frozen = plan["frozen_contracts"]
    candidate = receipt.get("candidate_checkpoint_sha256")
    return (
        isinstance(run, str) and bool(re.fullmatch(r"[1-9][0-9]{0,23}", run))
        and attempt == "1" and proof.get("baseline_bound") is True
        and proof.get("candidate_bound") is True and receipt.get("status") == "PROMOTED"
        and proof.get("candidate_checkpoint_sha256") == candidate
        and isinstance(candidate, str) and bool(re.fullmatch(r"[0-9a-f]{64}", candidate))
        and candidate != baseline["checkpoint_sha256"]
        and receipt.get("parent_checkpoint_sha256") == baseline["checkpoint_sha256"]
        and receipt.get("config") == baseline["configuration"]
        and receipt.get("evaluation_contract_sha256") == frozen["evaluation_contract_sha256"]
        and receipt.get("anchor_sha256") == frozen["anchor_sha256"]
    )


def existing(slot=DEST):
    if not slot.exists():
        return None
    need(slot.is_dir() and not slot.is_symlink(), "G67_CUSTODY_SLOT_SHAPE")
    r = read(slot / "custody.json")
    need(r["protocol_git_blob"] == g67.PROTOCOL_BLOB
         and r["production_authority"] is False and r["successor_selected"] is False
         and r["sha256"] == g67.sha({k:v for k,v in r.items() if k != "sha256"}),
         "G67_EXISTING_CUSTODY_BINDING")
    expected = {"candidate.pt", "continuity.json.gz", "continuity-receipt.json",
                "training-receipt.json", "corpus-manifest.json", "brain-base.json"}
    need(set(r["files"]) == expected, "G67_CUSTODY_FILE_SET")
    for name, value in r["files"].items():
        p = slot / name
        need(p.is_file() and not p.is_symlink() and digest(p) == value, "G67_EXISTING_CUSTODY_BYTES")
    return r


def reserve(plan, receipt, proof, state, manifest, rec, *, slot=DEST):
    run, attempt = os.environ.get("GITHUB_RUN_ID"), os.environ.get("GITHUB_RUN_ATTEMPT")
    if not local_input_eligible(plan, receipt, proof, run, attempt):
        return {"status":"HOLD_NO_ELIGIBLE_G67_LOCAL_INPUT","archive":None,
                "production_authority":False,"successor_selected":False}
    need(os.getenv("GITHUB_ACTIONS") == "true"
         and os.getenv("GITHUB_REPOSITORY") == plan["baseline"]["repository"]
         and os.getenv("GITHUB_REF") == "refs/heads/main", "G67_CUSTODY_SCOPE")
    prior = existing(slot)
    if prior is not None:
        return {"status":"HOLD_PROTOCOL_INPUT_ALREADY_RESERVED","archive":str(slot),
                "reserved_input_receipt_sha256":prior["sha256"],
                "reserved_producer_run":prior["producer_run"],"production_authority":False,
                "successor_selected":False}
    import torch
    from janus_model.train_registry import load_checkpoint

    p = plan["baseline"]
    inputs = {
        "candidate.pt": RUNTIME / "candidate.pt",
        "continuity-receipt.json": RUNTIME / "native-continuity/latest-receipt.json",
        "training-receipt.json": RUNTIME / "training-receipt.json",
        "corpus-manifest.json": RUNTIME / "corpus/corpus_manifest.json",
        "brain-base.json": RUNTIME / "brain-base.json",
    }
    need(all(x.is_file() and not x.is_symlink() and x.stat().st_size > 0 for x in inputs.values()),
         "G67_CUSTODY_SOURCE_MISSING")
    need(digest(p["checkpoint_path"]) == p["checkpoint_sha256"]
         and digest(inputs["candidate.pt"]) == receipt["candidate_checkpoint_sha256"]
         and read(inputs["training-receipt.json"]) == receipt
         and digest(inputs["training-receipt.json"]) == proof["training_receipt_sha256"]
         and read(inputs["continuity-receipt.json"]) == rec
         and receipt["continuity"]["receipt"] == rec
         and portable.verify(rec) and portable.verify(manifest)
         and manifest["sha256"] == rec["manifest_sha256"],"G67_CUSTODY_SOURCE_BINDING")
    identity = manifest["identity"]
    corpus = read(inputs["corpus-manifest.json"])
    brain = read(inputs["brain-base.json"])
    need(identity["parent"] == p["checkpoint_sha256"] == brain["checkpoint_sha256"]
         and identity["config"] == p["configuration"]
         and identity["corpus"] == digest(inputs["corpus-manifest.json"])
         and identity["train"] == digest(RUNTIME / "corpus/train.txt")
         and identity["holdout"] == digest(RUNTIME / "corpus/holdout.txt")
         and identity["anchor"] == receipt["anchor_sha256"]
         and identity["steps"] == manifest["step"] == rec["step"] == receipt["steps"]
         and corpus["source_digest"] == receipt["source_digest"]
         and corpus["source_commit"] == receipt["source_commit"],"G67_CUSTODY_CORPUS_LINEAGE")
    candidate, obj = load_checkpoint(inputs["candidate.pt"], expected_sha256=receipt["candidate_checkpoint_sha256"])
    tensors = candidate.state_dict()
    need(set(tensors) == set(state["model"])
         and all(torch.equal(v, state["model"][k]) for k,v in tensors.items())
         and obj["meta"]["parent_checkpoint_sha256"] == p["checkpoint_sha256"]
         and obj["meta"]["source_digest"] == receipt["source_digest"],
         "G67_CUSTODY_WEIGHTS_OPTIMIZER_BINDING")
    # The local continuity reader has already verified the sealed typed
    # payload. Preserve exact bytes, including optimizer/RNG and trace.
    original = RUNTIME / "native-continuity/latest.json"
    need(original.is_file() and not original.is_symlink()
         and 0 < original.stat().st_size <= continuity.MAX_FILE, "G67_CUSTODY_CONTINUITY_BOUND")
    raw = original.read_bytes()
    packed = gzip.compress(raw, compresslevel=6, mtime=0)
    need(gzip.decompress(packed) == raw, "G67_CUSTODY_ROUNDTRIP")
    slot.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".g67-input-",dir=slot.parent))
    try:
        for name, source in inputs.items():
            target = stage / name
            shutil.copyfile(source,target)
            need(digest(target) == digest(source),"G67_CUSTODY_COPY_MISMATCH")
        (stage / "continuity.json.gz").write_bytes(packed)
        files = {f.name:digest(f) for f in sorted(stage.iterdir())}
        record = {
            "schema":"janus.native.generation67.reserved_input.v1",
            "status":"RESERVED_LOCAL_INPUT__INDEPENDENT_SELECTION_AND_EXAMS_HOLD",
            "protocol_git_blob":g67.PROTOCOL_BLOB,
            "producer_run":run,"producer_attempt":attempt,"producer_head":brain["head_sha"],
            "baseline_sha256":p["checkpoint_sha256"],"candidate_sha256":receipt["candidate_checkpoint_sha256"],
            "continuity_manifest_sha256":manifest["sha256"],"continuity_payload_sha256":manifest["payload_sha256"],
            "continuity_uncompressed_sha256":digest(original),"train_sha256":identity["train"],
            "holdout_sha256":identity["holdout"],"source_commit":receipt["source_commit"],
            "source_digest":receipt["source_digest"],"files":files,
            "raw_corpus_text_archived":False,"parent_optimizer_rng_provenance_established":False,
            "source_publication_pending":True,"successor_selected":False,
            "independent_exam":False,"production_authority":False,"gs_delta":0,
        }
        record["sha256"] = g67.sha(record)
        (stage / "custody.json").write_text(json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+"\n")
        need(not slot.exists(),"G67_CUSTODY_SLOT_RACE")
        os.rename(stage,slot)
        need(existing(slot)["sha256"] == record["sha256"],"G67_CUSTODY_READBACK")
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {"status":record["status"],"archive":str(slot),"custody_sha256":record["sha256"],
            "candidate_sha256":record["candidate_sha256"],"production_authority":False,
            "successor_selected":False}
