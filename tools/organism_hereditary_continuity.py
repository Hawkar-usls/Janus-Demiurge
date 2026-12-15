"""Paired historical/current native capability replay. Read only, no promotion."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import torch
from janus_model.checkpoint_admission import PROMOTED, PROMOTED_STATE, preflight
from janus_model.train_registry import load_checkpoint
from janus_model.extensions.native_portable import roundtrip, canonical, seal
from janus_model.competency_baseline import TASKS, SEED, MAX_NEW_TOKENS, score_response, suite_digest
from janus_model.model import ByteTokenizer
from tools import essence_v16_real_checkpoint_bench as frozen

HISTORY = "e229fe47c12acfc21c04413914815800d6be16a2"

def hash_bytes(raw):
    return hashlib.sha256(raw).hexdigest()

def source(path):
    return subprocess.check_output(["git", "show", HISTORY + ":" + path], timeout=30)

def gate(old, current, restored_old, restored_current):
    """Require exact replay, and no lost task or increased loss beyond existing noise band."""
    if old != restored_old or current != restored_current:
        return "HOLD_PORTABLE_REPLAY_MISMATCH"
    if any(a["exact_match"] and not b["exact_match"] for a,b in zip(old["tasks"],current["tasks"])):
        return "HOLD_HISTORICAL_TASK_REGRESSION"
    if any(current["cohorts"][k]["loss"] > old["cohorts"][k]["loss"] * 1.0005 for k in old["cohorts"]):
        return "HOLD_HISTORICAL_LOSS_REGRESSION"
    if not any(a["exact_match"] for a in old["tasks"]):
        return "HOLD_NO_DEMONSTRATED_HISTORICAL_TASK_SKILL"
    return "PUBLIC_REPLAY_NONREGRESSION_PASS_NOT_BLIND"

@torch.inference_mode()
def evaluate(model, datasets):
    model.eval()
    cohorts = {}
    for name, batches in datasets.items():
        hashes = []; losses = []; correct = 0; total = 0
        for x,y in batches:
            logits, loss = model(x,y)
            if not bool(torch.isfinite(logits).all()) or not math.isfinite(float(loss)):
                raise ValueError("NONFINITE_EVALUATION")
            hashes.append(hash_bytes(bytes(logits.contiguous().view(torch.uint8).reshape(-1).tolist())))
            losses.append(float(loss))
            correct += int((logits.argmax(-1)==y).sum())
            total += y.numel()
        cohorts[name]={"loss":sum(losses)/len(losses),"correct_tokens":correct,"tokens":total,"logit_hashes":hashes}
    results=[]
    for i,(task, question, expected) in enumerate(TASKS):
        prompt=f"Q: {question}\nJANUS:"
        ids=ByteTokenizer.encode(prompt,bos=True)
        if len(ids)>model.config.context_length:
            raise ValueError("CONTEXT_OVERFLOW")
        torch.manual_seed(SEED+i)
        decoded=ByteTokenizer.decode(model.generate(torch.tensor([ids]),max_new_tokens=MAX_NEW_TOKENS,temperature=.65,top_k=20)[0].tolist())
        results.append({"task":task,**score_response(question,expected,decoded)})
    return {"cohorts":cohorts,"tasks":results}

def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output=Path("runtime/hereditary-continuity")
    output.mkdir(parents=True,exist_ok=False)
    before={str(p):hash_bytes(p.read_bytes()) for p in (PROMOTED,PROMOTED_STATE)}
    current_digest=preflight(PROMOTED)
    if (frozen.blob_sha(frozen.FROZEN)!=frozen.FROZEN_BLOB or frozen.blob_sha(frozen.ANCHOR)!=frozen.ANCHOR_BLOB or frozen.blob_sha(Path("janus_model/model.py"))!=frozen.MODEL_BLOB):
        raise ValueError("PUBLIC_SOURCE_PIN")
    fixture=frozen.json_read(frozen.FROZEN)
    datasets=frozen.build_inputs(fixture)
    raw=source("janus_model/checkpoints/promoted.pt")
    journal=source("janus_model/state/JANUS_MODEL_STATE.json")
    git_blob=lambda b:hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
    if (git_blob(raw)!=frozen.CHECKPOINT_GIT_BLOB or hash_bytes(raw)!=frozen.CHECKPOINT_SHA256 or git_blob(journal)!=frozen.STATE_GIT_BLOB or json.loads(journal)["checkpoint_sha256"]!=frozen.CHECKPOINT_SHA256):
        raise ValueError("HISTORICAL_PIN")
    with tempfile.TemporaryDirectory() as td:
        historical=Path(td)/"historical.pt";historical.write_bytes(raw)
        old,_=load_checkpoint(historical,expected_sha256=frozen.CHECKPOINT_SHA256)
        current,_=load_checkpoint(PROMOTED,expected_sha256=current_digest)
        old.eval();current.eval()
        a=evaluate(old,datasets);b=evaluate(current,datasets)
        restored_a,pa=roundtrip(old,frozen.CHECKPOINT_SHA256,output/"historical-portable")
        restored_b,pb=roundtrip(current,current_digest,output/"current-portable")
        ar=evaluate(restored_a,datasets);br=evaluate(restored_b,datasets)
        after_current=evaluate(current,datasets)
        if b!=after_current or before!={str(p):hash_bytes(p.read_bytes()) for p in (PROMOTED,PROMOTED_STATE)} or historical.read_bytes()!=raw:
            raise ValueError("ORIGINAL_MODEL_MUTATED")
        result=seal({"schema":"janus.organism.hereditary_continuity.r13a.v1",
            "run_id":os.environ.get("GITHUB_RUN_ID"),"source_commit":os.environ.get("GITHUB_SHA"),
            "historical_commit":HISTORY,"historical_sha256":frozen.CHECKPOINT_SHA256,"current_sha256":current_digest,
            "public_suite_sha256":suite_digest(),"frozen_probe_blob":frozen.FROZEN_BLOB,"anchor_blob":frozen.ANCHOR_BLOB,
            "historical":a,"current":b,"historical_restored":ar,"current_restored":br,
            "historical_portability":pa,"current_portability":pb,
            "current_before_after_exact":True,"original_files_unchanged":True,
            "historical_replay_exact":a==ar,"current_replay_exact":b==br,
            "status":gate(a,b,ar,br),"public_not_blind":True,"training_performed":False,
            "knowledge_transfer_proven":False,"production_authority":False,"independent_snap":False,
            "gs_delta":None,"paid_budget":0,"provider_calls":0})
    (output/"RECEIPT.json").write_bytes(canonical(result)+b"\n")
    print("HEREDITARY_CONTINUITY",json.dumps({k:result[k] for k in ("status","historical_sha256","current_sha256","historical_replay_exact","current_replay_exact","current_before_after_exact","sha256")},sort_keys=True))
    for label in ("historical","current"):
        print(label.upper(),json.dumps({"loss":{k:v["loss"] for k,v in result[label]["cohorts"].items()},"tasks":result[label]["tasks"]},sort_keys=True))

if __name__=="__main__":
    main()
