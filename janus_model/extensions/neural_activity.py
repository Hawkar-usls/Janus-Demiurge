"""Passive CPU neural activity metrology; no scheduling, learning or admission.

Each successful synchronous CPU operation is measured in its own process.
Wall intervals include framework overhead, not proof of constant CPU use.
UTC clock alignment across machines is unverified. Failed/absent telemetry
never proves inactivity. No input text, tensors, credentials or output content.
"""
from __future__ import annotations
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import time
import sys

SCHEMA = "janus.neural.activity.span.v1"
HEX = re.compile(r"[0-9a-f]{64}")
SHA = re.compile(r"[0-9a-f]{40}")
KINDS = {"TRAIN_STEP", "NATIVE_GENERATE"}
MAX_SPANS = 4096

def seal(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

@contextlib.contextmanager
def observe(kind, state_sha, ordinal):
    directory = os.environ.get("JANUS_NEURAL_ACTIVITY_DIR")
    if not directory:
        yield
        return
    # Instrumentation is scoped to an existing Actions execution. No external calls.
    run = os.environ.get("GITHUB_RUN_ID","")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT","")
    source = os.environ.get("JANUS_NEURAL_ACTIVITY_SOURCE","")
    if (os.environ.get("GITHUB_REPOSITORY") != "Hawkar-usls/Janus-Demiurge"
        or os.environ.get("GITHUB_REF") != "refs/heads/main"
        or not re.fullmatch(r"[0-9]{1,20}",run)
        or not re.fullmatch(r"[0-9]{1,10}",attempt)
        or not SHA.fullmatch(source) or kind not in KINDS
        or not isinstance(state_sha,str) or not HEX.fullmatch(state_sha)
        or type(ordinal) is not int or not 1<=ordinal<=MAX_SPANS):
        print("NEURAL_METROLOGY_HOLD=SCOPE",file=sys.stderr)
        yield
        return
    wall0, mono0, cpu0 = time.time_ns(),time.monotonic_ns(),time.process_time_ns()
    yield
    cpu1, mono1, wall1 = time.process_time_ns(),time.monotonic_ns(),time.time_ns()
    row={"schema":SCHEMA,"run_id":run,"attempt":attempt,"source_sha":source,
         "operation":kind,"state_reference_sha256":state_sha,"ordinal":ordinal,
         "state_reference_kind":"TRAINING_ATTEMPT_IDENTITY" if kind=="TRAIN_STEP" else "BASE_CHECKPOINT_BYTES",
         "process_id":os.getpid(),"start_utc_ns":wall0,"end_utc_ns":wall1,
         "elapsed_monotonic_ns":mono1-mono0,"process_cpu_ns":cpu1-cpu0,
         "clock_cross_runner_verified":False,"authority_delta":0}
    row["sha256"]=seal(row)
    try:
        root=Path(directory)
        root.mkdir(parents=True,exist_ok=True)
        path=root/f"{kind}-{ordinal:04d}.json"
        # Exclusive creation prevents duplicate measurements on resume/replay.
        with path.open("x",encoding="utf-8") as f:
            f.write(json.dumps(row,sort_keys=True)+"\n")
    except OSError:
        # A sensor fault must never change a training/inference decision.
        print("NEURAL_METROLOGY_HOLD=WRITE",file=sys.stderr)
