"""Independent G67 baseline custody readback; no candidate or gradient update.

NIMB already preserved generation 66's real AdamW/RNG state. Read the exact
historical Git blobs in a read-only separate runner and compare to the frozen
working checkpoint. This is a prerequisite, not candidate HEREDITY PASS.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import torch

from janus_model.extensions import generation67_proof as g67
from janus_model.extensions import native_continuity as c
from janus_model.extensions import native_portable as p
from janus_model.train_registry import load_checkpoint

SOURCE = Path("runtime/g67-parent-custody/source")
OUT = Path("runtime/g67-parent-custody")
TRAINING = Path("janus_model/receipts/training-49035906207.json")
HISTORICAL = Path("janus_model/state/nimb_swarm/r2a-generation66/49038621112-1/result.json")
TRAINING_BLOB = "e9ae7c71c80bb3c258462e2001eb682f4232489e"
HISTORICAL_BLOB = "8ee71b1a3802c06fb8242d3ace057b90d3ed9a3c"
STATE_BLOB = "32551cd59c834bd8a3578a1ab45a15ea7c8c6e1a"
RECEIPT_BLOB = "8ea15cf34a4567fd27c5b41bede7e4cd3fa47867"
MANIFEST = "4e34304657bf9ac829adf6dfa352c6fa1346c804352ca90c53eda0f07dc6cc2c"
PAYLOAD = "7ad31dd7f637da47cf6e2b01c2420467b0d3150ac94117303f82fc0ff91df913"
RECEIPT = "f0dee26d0bfe1095a7872b7c1c672738a2e7923b0ff376854e702f020dbed12c"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_bound(path, blob, ceiling):
    need(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= ceiling,
         "G67_PARENT_SOURCE_FILE")
    raw = path.read_bytes()
    need(g67.blob_sha(raw) == blob, "G67_PARENT_GIT_BLOB_MISMATCH")
    return json.loads(raw)


def bind(value):
    tree,raw=p.pack(value)
    return p.digest(p.canonical(tree)+raw)


def replay():
    need(os.getenv("GITHUB_ACTIONS") == "true"
         and os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge"
         and os.getenv("GITHUB_REF") == "refs/heads/main"
         and os.getenv("GITHUB_RUN_ATTEMPT") == "1", "G67_PARENT_INDEPENDENT_SCOPE")
    plan=g67.load_protocol()
    baseline=plan["baseline"]
    trained=read_bound(TRAINING,TRAINING_BLOB,2_000_000)
    old=read_bound(HISTORICAL,HISTORICAL_BLOB,2_000_000)
    wrapped=read_bound(SOURCE/"latest.json",STATE_BLOB,c.MAX_FILE)
    rec=read_bound(SOURCE/"latest-receipt.json",RECEIPT_BLOB,1_000_000)
    need(p.verify(rec) and p.verify(old) and rec["sha256"] == RECEIPT
         and rec["manifest_sha256"] == MANIFEST and rec["payload_sha256"] == PAYLOAD
         and trained["status"] == "PROMOTED"
         and trained["candidate_checkpoint_sha256"] == baseline["checkpoint_sha256"]
         and trained["continuity"]["receipt"] == rec
         and old["source_manifest"] == MANIFEST and old["source_payload"] == PAYLOAD
         and old["parent_checkpoint_sha256"] == baseline["checkpoint_sha256"]
         and old["rng_restored"] is True and old["source_optimizer_step"] == 24
         and old["production_promotion"] is False, "G67_PARENT_HISTORICAL_LINEAGE")
    ident=wrapped["manifest"]["identity"]
    c.configure()
    state, manifest=c.read(SOURCE,ident,MANIFEST)
    need(ident["config"] == baseline["configuration"] == trained["config"]
         and ident["parent"] == trained["parent_checkpoint_sha256"]
         and manifest["step"] == rec["step"] == trained["steps"] == 24
         and p.digest(p.canonical(state["trace"])) == rec["trace_sha256"],
         "G67_PARENT_NATIVE_TRACE")
    model,_=load_checkpoint(baseline["checkpoint_path"], expected_sha256=baseline["checkpoint_sha256"])
    need(set(model.state_dict()) == set(state["model"])
         and all(torch.equal(v,state["model"][k]) for k,v in model.state_dict().items()),
         "G67_PARENT_WEIGHTS_NOT_WORKING_BASELINE")
    opt=torch.optim.AdamW(model.parameters(),lr=ident["lr"],weight_decay=.01)
    gen=torch.Generator()
    trace=c.restore(SOURCE,ident,MANIFEST,model,opt,gen)
    need(trace == state["trace"]
         and bind(dict(model.state_dict())) == bind(state["model"])
         and bind(opt.state_dict()) == bind(state["optimizer"])
         and all(v["step"].item() == 24 for v in opt.state.values())
         and random.getstate() == state["python_rng"]
         and torch.equal(torch.get_rng_state(),state["torch_rng"])
         and torch.equal(gen.get_state(),state["batch_rng"]), "G67_PARENT_EXACT_COLD_RESTORE")
    actual=c.fingerprint()
    compatible={key:actual[key] == ident["runtime"][key]
                for key in ("torch","python","machine","threads","interop_threads","deterministic","mkldnn")}
    report={
        "schema":"janus.maat.g67.parent_custody_readback.r1",
        "status":"PARENT_EXACT_COLD_RESTORE_PASS__CANDIDATE_HEREDITY_HOLD",
        "protocol_git_blob":g67.PROTOCOL_BLOB,"run":os.getenv("GITHUB_RUN_ID"),
        "attempt":os.getenv("GITHUB_RUN_ATTEMPT"),"evaluator_commit":os.getenv("GITHUB_SHA"),
        "evaluator_sha256":c.filehash(__file__),"baseline_sha256":baseline["checkpoint_sha256"],
        "source_run":"49035906207","source_training_git_blob":TRAINING_BLOB,
        "historical_r2a_git_blob":HISTORICAL_BLOB,"source_state_git_blob":STATE_BLOB,
        "source_receipt_git_blob":RECEIPT_BLOB,"source_manifest_sha256":MANIFEST,
        "source_payload_sha256":PAYLOAD,"source_trace_sha256":rec["trace_sha256"],
        "weights_sha256":bind(dict(model.state_dict())),"optimizer_sha256":bind(opt.state_dict()),
        "optimizer_step":24,"optimizer_parameter_states":len(opt.state),
        "rng_restored":{"python":True,"torch":True,"sampler":True},
        "runtime_compatibility":compatible,"exact_training_replay_claimed":False,
        "gradient_updates":0,"candidate_inheritance_verified":False,
        "full_heredity_exam":"HOLD","development_proven":False,"production_authority":False,"gs_delta":0,
    }
    report["sha256"]=g67.sha(report)
    (OUT/"parent-custody.json").write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("G67_MAAT_PARENT_CUSTODY="+json.dumps(report,sort_keys=True,allow_nan=False),flush=True)

if __name__ == "__main__":
    replay()
