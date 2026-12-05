"""Stage a HELIOS task for the exact checkpoint without publishing or activating it."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
from janus_model.extensions.helios_calibration import canonical
from tools.extensions.helios_native_calibration import export_task

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def prepare(previous_path, expected_previous_sha, checkpoint, anchor, source_commit, worker_sha, out):
    if not re.fullmatch(r"[a-f0-9]{64}", expected_previous_sha or ""):
        raise ValueError("PREVIOUS_TASK_SHA_REQUIRED")
    if not re.fullmatch(r"[a-f0-9]{40}", source_commit or "") or not re.fullmatch(r"[a-f0-9]{64}", worker_sha or ""):
        raise ValueError("PINNED_SOURCE_REQUIRED")
    raw=previous_path.read_bytes()
    if len(raw)>2_000_000 or sha(raw)!=expected_previous_sha:
        raise ValueError("PREVIOUS_TASK_HASH_REJECTED")
    previous=json.loads(raw)
    if previous.get("schema")!="janus.helios.calibration_task.v1" or previous.get("anchor_is_training_source") is not False:
        raise ValueError("PREVIOUS_TASK_SCHEMA_REJECTED")
    training=previous.get("training_text"); adaptive=previous.get("adaptive_text")
    if not isinstance(training,str) or not isinstance(adaptive,str) or sha(training.encode())!=previous.get("training_sha256") or sha(adaptive.encode())!=previous.get("adaptive_sha256"):
        raise ValueError("PREVIOUS_CORPUS_HASH_REJECTED")
    registry=previous.get("registry_source_commit")
    if not isinstance(registry,str) or not re.fullmatch(r"[a-f0-9]{40}",registry):
        raise ValueError("REGISTRY_COMMIT_REJECTED")
    task=export_task(checkpoint,training+"\n\n"+adaptive,registry,source_commit,anchor.read_text(encoding="utf8"),worker_sha)
    encoded=canonical(task)+b"\n"; task_sha=sha(encoded)
    task_path=out/"tasks"/(task_sha+".json");task_path.parent.mkdir(parents=True,exist_ok=True)
    if task_path.exists() and task_path.read_bytes()!=encoded:
        raise ValueError("TASK_HISTORY_IS_IMMUTABLE")
    task_path.write_bytes(encoded)
    manifest={"schema":"janus.helios.task_manifest.v1","task_path":"tasks/"+task_sha+".json","task_sha256":task_sha}
    for key in ("checkpoint_sha256","exporter_sha256","model_source_sha256","native_source_commit","registry_source_commit","worker_sha256"):
        manifest[key]=task[key]
    (out/"LATEST.json").write_bytes(canonical(manifest)+b"\n")
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous-task",type=Path,required=True)
    p.add_argument("--previous-sha",required=True)
    p.add_argument("--checkpoint",type=Path,default=Path("janus_model/checkpoints/promoted.pt"))
    p.add_argument("--anchor",type=Path,default=Path("janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt"))
    p.add_argument("--source-commit",required=True)
    p.add_argument("--worker-sha",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=prepare(a.previous_task,a.previous_sha,a.checkpoint,a.anchor,a.source_commit,a.worker_sha,a.out)
    print(json.dumps({"status":"STAGED_ONLY","task_sha256":result["task_sha256"],"checkpoint_sha256":result["checkpoint_sha256"]}))
if __name__=="__main__": main()


