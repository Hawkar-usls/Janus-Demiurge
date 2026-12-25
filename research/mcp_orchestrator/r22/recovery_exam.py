"""Fixed deterministic CPU recovery exam for a real R2 JANUS output adapter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time

import torch
from torch import nn

from janus_model.checkpoint_admission import PROMOTED, sha256_file
from janus_model.train_registry import load_checkpoint
from nimb_r2 import Journal
from research.mcp_orchestrator.r2.train_worker import LanguageRoute, PARENT, make_batch, make_rows
from research.mcp_orchestrator.r21.recovery_policy import canonical, seal, sha, verify
from research.mcp_orchestrator.r22.recovery_contract import (
    CHECKPOINT_STEP, COMPARISONS, MAX_ARTIFACT_BYTES, TOTAL_STEPS, validate_receipt,
)


def atomic(path, emit):
    with path.with_suffix(".tmp").open("xb") as tmp:
        emit(tmp)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(path.with_suffix(".tmp"), path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def write_json(path, data):
    atomic(path, lambda f: f.write(canonical(data) + b"\n"))


def model_digest(model):
    return sha({key: tensor_digest(value) for key, value in model.state_dict().items()})


def tensor_digest(tensor):
    tensor = tensor.detach().cpu().contiguous()
    raw = tensor.reshape(-1).view(torch.uint8).tolist()
    return sha([str(tensor.dtype), list(tensor.shape), hashlib.sha256(bytes(raw)).hexdigest()])


def tree_digest(value):
    if isinstance(value, torch.Tensor):
        return {"tensor": tensor_digest(value)}
    if isinstance(value, dict):
        return {str(k): tree_digest(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [tree_digest(v) for v in value]
    return value


def identity():
    return {
        "run": int(os.environ["GITHUB_RUN_ID"]),
        "attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]),
        "head": os.environ["WORKER_COMMIT"],
        "parent": PARENT,
        "torch": str(torch.__version__),
        "python": sys.version.split()[0],
        "contract": sha({"steps": TOTAL_STEPS, "checkpoint": CHECKPOINT_STEP,
                         "batch": 8, "sampler_seed": 2719, "torch_seed": 2721}),
    }


def get_checkpoint(path, receipt, expected):
    if not verify(receipt) or receipt["identity"] != expected or receipt["step"] != CHECKPOINT_STEP:
        raise ValueError("CHECKPOINT_IDENTITY")
    if not path.is_file() or path.is_symlink() or not 0 < path.stat().st_size <= MAX_ARTIFACT_BYTES:
        raise ValueError("CHECKPOINT_SIZE_OR_MISSING")
    if sha256_file(path) != receipt["checkpoint_sha256"]:
        raise ValueError("CHECKPOINT_SHA256")
    state = torch.load(path, map_location="cpu", weights_only=True)
    validate_state(state, expected)
    return state


def validate_state(state, expected):
    keys = {"identity", "step", "adapter", "optimizer", "python_rng", "torch_rng", "trace"}
    if set(state) != keys or state["identity"] != expected or state["step"] != CHECKPOINT_STEP:
        raise ValueError("CHECKPOINT_CONTENT")
    if [row["step"] for row in state["trace"]] != list(range(1, CHECKPOINT_STEP + 1)):
        raise ValueError("CHECKPOINT_STEP_SEQUENCE")


def prepare():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = False
    torch.manual_seed(2721)
    model, _ = load_checkpoint(PROMOTED, PARENT)
    route = LanguageRoute(model, "linear")
    route.adapter = nn.Sequential(route.adapter, nn.Dropout(0.15))
    route.train()
    optimizer = torch.optim.AdamW(route.adapter.parameters(), lr=0.002, foreach=False, fused=False)
    return route, optimizer, random.Random(2719)


def snapshot(route, optimizer, rng, trace, step):
    return {
        "identity": identity(),
        "step": step,
        "adapter": route.adapter.state_dict(),
        "optimizer": optimizer.state_dict(),
        "python_rng": rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "trace": trace,
    }


def train(out, mode, saved=None):
    route, optimizer, rng = prepare()
    before = model_digest(route.base)
    start = 0
    trace = []
    if saved is not None:
        route.adapter.load_state_dict(saved["adapter"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        rng.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"])
        trace = list(saved["trace"])
        start = saved["step"]

    train_rows = make_rows("train")
    end = CHECKPOINT_STEP if mode == "interrupt" else TOTAL_STEPS
    cpu_start = time.process_time()
    for step in range(start + 1, end + 1):
        ids = [rng.randrange(len(train_rows)) for _ in range(8)]
        x, y = make_batch(train_rows, ids, answer_only=True)
        optimizer.zero_grad(set_to_none=True)
        _, loss = route(x, y)
        if not torch.isfinite(loss):
            raise ValueError("NONFINITE_LOSS")
        loss.backward()
        optimizer.step()
        trace.append({"step": step, "batch_sha256": sha(ids), "loss_hex": float(loss.detach()).hex()})

    state = snapshot(route, optimizer, rng, trace, end)
    if model_digest(route.base) != before or sha256_file(PROMOTED) != PARENT:
        raise ValueError("FROZEN_PARENT_CHANGED")
    if mode == "interrupt":
        checkpoint = out / "step09.pt"
        atomic(checkpoint, lambda f: torch.save(state, f))
        write_json(out / "checkpoint.json", seal({
            "identity": identity(), "step": end, "checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_bytes": checkpoint.stat().st_size, "trace_sha256": sha(trace),
            "cpu_seconds": time.process_time() - cpu_start,
        }))
        # Publish the committed step first. The parent observes it then SIGKILLs this child.
        while True:
            signal.pause()

    route.eval()
    probes, _ = make_batch(make_rows("test"), list(range(8)), answer_only=True)
    with torch.no_grad():
        logits, _ = route(probes)
    digests = {key: sha(tree_digest(state[key])) for key in COMPARISONS if key != "probe_logits"}
    digests["probe_logits"] = tensor_digest(logits)
    return {"identity": identity(), "frozen_parent": before, "steps": len(trace) - start,
            "digests": digests, "trace": trace, "cpu_seconds": time.process_time() - cpu_start}


def interrupt(out):
    checkpoint_receipt = out / "checkpoint.json"
    with subprocess.Popen([sys.executable, "-m", __spec__.name, "child", "--out", str(out)]) as child:
        try:
            deadline = time.monotonic() + 60
            while not checkpoint_receipt.exists():
                if child.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("CHILD_DID_NOT_COMMIT_CHECKPOINT")
                time.sleep(0.05)
        finally:
            if child.poll() is None:
                child.kill()
            code = child.wait()
    if code != -signal.SIGKILL:
        raise RuntimeError("EXPECTED_SIGKILL")
    baseline = train(out, "baseline")
    checkpoint = json.loads(checkpoint_receipt.read_text())
    journal = Journal(out / "nimb.sqlite")
    saved_state = journal.state(checkpoint)
    branch = journal.fork(0, saved_state)
    event = journal.record(branch, "interrupted", "ABORTED", {
        "child_exit": code, "step": CHECKPOINT_STEP, "checkpoint_sha256": checkpoint["checkpoint_sha256"],
    })
    write_json(out / "interrupted.json", seal({
        "identity": identity(), "checkpoint_receipt": checkpoint["sha256"],
        "nimb_state": saved_state, "nimb_branch": branch, "nimb_event": event,
        "child_exit": code, "baseline": baseline,
    }))


def reject(call):
    try:
        call()
    except ValueError:
        return True
    return False


def recover(out, incoming, artifact_digest):
    prior = json.loads((incoming / "interrupted.json").read_text())
    receipt = json.loads((incoming / "checkpoint.json").read_text())
    expected = identity()
    baseline = prior["baseline"]
    if not (verify(prior) and prior["identity"] == expected and prior["child_exit"] == -9
            and prior["checkpoint_receipt"] == receipt["sha256"]
            and baseline["identity"] == expected and baseline["steps"] == TOTAL_STEPS):
        raise ValueError("INTERRUPTION_EVIDENCE")
    checkpoint = incoming / "step09.pt"
    saved = get_checkpoint(checkpoint, receipt, expected)
    if not re.fullmatch("[a-f0-9]{64}", artifact_digest or ""):
        raise ValueError("ARTIFACT_DIGEST")
    if receipt["trace_sha256"] != sha(saved["trace"]) or saved["trace"] != baseline["trace"][:CHECKPOINT_STEP]:
        raise ValueError("SAVED_PREFIX_MISMATCH")

    corrupt = out / "corrupt.pt"
    payload = checkpoint.read_bytes()
    corrupt.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
    guards = {
        "corrupt_checkpoint": reject(lambda: get_checkpoint(corrupt, receipt, expected)),
        "foreign_run": reject(lambda: get_checkpoint(checkpoint, receipt, {**expected, "run": expected["run"] + 1})),
        "missing_checkpoint": reject(lambda: get_checkpoint(out / "missing.pt", receipt, expected)),
        "omitted_rng": reject(lambda: validate_state({k: v for k, v in saved.items() if k != "torch_rng"}, expected)),
    }
    corrupt.unlink()

    journal_path = out / "nimb.sqlite"
    journal_path.write_bytes((incoming / "nimb.sqlite").read_bytes())
    journal = Journal(journal_path)
    memory = journal.memory()
    if prior["nimb_event"] not in {event["id"] for event in memory["events"]} or memory["conflicts"]:
        raise ValueError("NIMB_INTERRUPTION_MEMORY")
    branch = journal.restore(prior["nimb_branch"], prior["nimb_state"], "resume-1")
    result = train(out, "resume", saved)
    pairs = {key: [baseline["digests"][key], result["digests"][key]] for key in COMPARISONS}
    matched = sum(a == b for a, b in zip(baseline["trace"], result["trace"], strict=True))
    passed = (all(a == b for a, b in pairs.values()) and all(guards.values()) and matched == TOTAL_STEPS
              and result["frozen_parent"] == baseline["frozen_parent"])
    event = journal.record(branch, "completed", "SUCCESS" if passed else "FAILURE", {
        "matched_steps": matched, "resumed_updates": result["steps"], "digests": pairs,
    })
    report = seal({
        "schema": "janus.mcp.r22.exam",
        "status": "PASS" if passed else "HOLD",
        "identity": expected,
        "child_exit": prior["child_exit"],
        "saved_step": saved["step"],
        "resumed_updates": result["steps"],
        "repeat_completed_steps": max(0, TOTAL_STEPS - saved["step"] - result["steps"]),
        "matched_steps": matched,
        "optimizer_updates": baseline["steps"] + saved["step"] + result["steps"],
        "frozen_parent_unchanged": result["frozen_parent"] == baseline["frozen_parent"],
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "checkpoint_bytes": receipt["checkpoint_bytes"],
        "checkpoint_artifact_digest": artifact_digest,
        "interruption_sha256": prior["sha256"],
        "digests": pairs,
        "guards": guards,
        "nimb": {"saved": prior["nimb_state"], "interruption": prior["nimb_event"], "completion": event},
        "cpu_seconds": {"baseline": baseline["cpu_seconds"], "before_crash": receipt["cpu_seconds"],
                        "resume": result["cpu_seconds"]},
        "production_authority": False,
        "gs_credit": 0,
    })
    write_json(out / "report.json", report)
    print("MCP_R22_REPORT=" + canonical(report).decode(), flush=True)
    if validate_receipt(report)["status"] != "PASS_CONTENT_ONLY":
        raise RuntimeError("RECOVERY_EXAM_HOLD")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("interrupt", "child", "recover"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--incoming", type=Path)
    parser.add_argument("--artifact-digest")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "child":
        train(args.out, "interrupt")
    elif args.mode == "interrupt":
        interrupt(args.out)
    else:
        recover(args.out, args.incoming, args.artifact_digest)


if __name__ == "__main__":
    main()
