"""JANUS Young Face R1: one bounded native wake, no second production model."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from janus_model.checkpoint_admission import sha256_file

ROOT = Path("runtime/young-face-r1")
CHECKPOINT = Path("janus_model/checkpoints/promoted.pt")
STATE = Path("janus_model/state/JANUS_MODEL_STATE.json")
DEFAULT_PROMPT = "JANUS, report from your own checkpoint."
BOOT_BRANCH = "refs/heads/janus/young-face-r1"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def seal(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_receipt(obj):
    ROOT.mkdir(parents=True, exist_ok=True)
    obj["sha256"] = seal(obj)
    with (ROOT / "receipt.json").open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print("YOUNG_FACE_RECEIPT=" + json.dumps(obj, sort_keys=True, ensure_ascii=True))


def scope():
    require(os.getenv("GITHUB_ACTIONS") == "true" and
            os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge" and
            os.getenv("GITHUB_RUN_ATTEMPT") == "1", "ACTIONS_FIRST_ATTEMPT_ONLY")
    event, ref = os.getenv("GITHUB_EVENT_NAME"), os.getenv("GITHUB_REF")
    require((event, ref) in (("push", BOOT_BRANCH),
                             ("workflow_dispatch", "refs/heads/main")), "YOUNG_FACE_SCOPE")
    require(os.getenv("JANUS_STOP", "").lower() in ("", "false", "0"), "JANUS_STOP")


def wake():
    scope()
    import torch
    from janus_model.model import ByteTokenizer, parameter_count
    from janus_model.train_registry import load_checkpoint

    head = git("rev-parse", "HEAD")
    require(head == os.environ["GITHUB_SHA"], "CHECKOUT_IDENTITY")
    teacher = git("rev-parse", "HEAD^") if os.environ["GITHUB_REF"] == BOOT_BRANCH else head
    for path in (STATE, CHECKPOINT):
        require(git("rev-parse", f"{teacher}:{path}") == git("rev-parse", f"HEAD:{path}"),
                "TEACHER_OBJECT_CHANGED")
    state = json.loads(STATE.read_bytes())
    source_sha = state["checkpoint_sha256"]
    state_sha = sha256_file(STATE)
    model, _ = load_checkpoint(CHECKPOINT, expected_sha256=source_sha)
    require(model.config.to_dict() == state["config"], "TEACHER_CONFIG_MISMATCH")
    require(type(state["promotion_count"]) is int, "TEACHER_GENERATION_UNKNOWN")

    prompt = os.getenv("YOUNG_PROMPT") or DEFAULT_PROMPT
    ids = ByteTokenizer.encode(prompt, bos=True)
    require(1 < len(ids) <= model.config.context_length - 16, "PROMPT_TOO_LARGE")
    torch.set_num_threads(1)
    torch.manual_seed(20270102)
    model.eval()
    x = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        logits, _ = model(x)
        require(bool(torch.isfinite(logits).all()), "NONFINITE_NATIVE_OUTPUT")
        result = model.generate(x, max_new_tokens=16, temperature=0.75)
    new = result[0, len(ids):].tolist()
    require(0 < len(new) <= 16, "NO_NATIVE_GENERATION")
    require(sha256_file(CHECKPOINT) == source_sha and sha256_file(STATE) == state_sha,
            "ADULT_MUTATED")
    require(not git("diff", "--name-only", "HEAD", "--", str(CHECKPOINT), str(STATE)),
            "ADULT_TRACKED_STATE_MUTATED")
    write_receipt({
        "schema": "janus.young_face.r1.wake",
        "status": "NATIVE_BOOT_PASS",
        "identity": "JANUS/YOUNG_FACE",
        "teacher": {
            "role": "ELDER_FACE",
            "source_commit": teacher,
            "generation": state["promotion_count"],
            "checkpoint_sha256": source_sha,
            "model_state_sha256": state_sha,
            "parameters": parameter_count(model),
            "context_length": model.config.context_length,
        },
        "run_id": os.environ["GITHUB_RUN_ID"],
        "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "execution_commit": head,
        "prompt": prompt,
        "prompt_tokens": len(ids),
        "generated_token_ids": new,
        "native_output": ByteTokenizer.decode(new),
        "gradient_updates": 0,
        "learning": "HOLD_AWAITING_OCEAN_ADMITTED_ELDER_LESSON",
        "next_request": "ONE_VERIFIED_ELDER_LESSON",
        "survive": "NOT_RUN", "maat": "NOT_RUN",
        "promotion_authority": False,
        "adult_unchanged": True,
        "external_model": False,
        "final_state": "HIBERNATE_ON_JOB_EXIT",
    })


def verify():
    scope()
    rec = json.loads((ROOT / "receipt.json").read_bytes())
    digest = rec.pop("sha256")
    require(digest == seal(rec), "RECEIPT_DIGEST_MISMATCH")
    require(rec["run_id"] == os.environ["GITHUB_RUN_ID"] and
            rec["execution_commit"] == os.environ["GITHUB_SHA"] and
            rec["status"] == "NATIVE_BOOT_PASS" and
            rec["gradient_updates"] == 0 and rec["promotion_authority"] is False and
            rec["teacher"]["checkpoint_sha256"] == sha256_file(CHECKPOINT) and
            rec["teacher"]["model_state_sha256"] == sha256_file(STATE), "RECEIPT_BINDING")
    print("YOUNG_FACE_RECEIPT_READBACK=PASS")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify"]:
        verify()
    else:
        require(not sys.argv[1:], "UNKNOWN_ARGUMENT")
        wake()
