"""Fail-closed, append-only JSONL provenance for JANUS Conductor decisions.

Call signal_read immediately after reading actual bytes; decision_committed
immediately after choosing. Publication is established separately by Actions.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path

def _emit(event):
    path=os.environ.get("JANUS_DECISION_PROVENANCE_JSONL")
    if not path:
        return None
    event["observed_at_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    event["schema"]="janus.conductor.decision_provenance.v1"
    event["authority_delta"]=0
    event["exam_eligible"]=False
    event["training_admitted"]=False
    raw=json.dumps(event,sort_keys=True,separators=(",",":")).encode()
    event["event_sha256"]=hashlib.sha256(raw).hexdigest()
    target=Path(path)
    target.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(target,os.O_CREAT|os.O_APPEND|os.O_WRONLY,0o600)
    try:
        os.write(fd,(json.dumps(event,sort_keys=True)+"\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    return event

def signal_read(*,cycle_id,decision_step,source_commit,signal_path,raw):
    if not isinstance(raw,bytes):
        raise ValueError("signal read requires actual bytes")
    return _emit({"event":"SIGNAL_READ","cycle_id":cycle_id,"decision_step":decision_step,
                  "source_commit":source_commit,"signal_path":signal_path,
                  "signal_sha256":hashlib.sha256(raw).hexdigest()})

def decision_committed(*,cycle_id,decision_step,source_commit,decision):
    raw=json.dumps(decision,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
    return _emit({"event":"DECISION_COMMITTED","cycle_id":cycle_id,"decision_step":decision_step,
                  "source_commit":source_commit,"decision_sha256":hashlib.sha256(raw).hexdigest()})
