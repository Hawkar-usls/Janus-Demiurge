"""Read-only SANDMAN public diagnostic, using existing Native Model selector."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
import torch
from janus_model.model import ByteTokenizer
from janus_model.train_registry import load_checkpoint
from janus_model.checkpoint_admission import preflight
from tools.chronos_causal_inversion_r2 import infer

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "janus_model/checkpoints/promoted.pt"
STATE = ROOT / "janus_model/state/JANUS_MODEL_STATE.json"
EXPECTED = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
REGISTRY_COMMIT = "4f1595aebed0531ffecdcbee3defc1a9a8cc875c"
MANIFESTS = {
    "research/sandman/SANDMAN_R1_FROZEN_NASA_EXCERPTS_2026-12-30.json": "7469f73acfdb0c16f7ea6cc961ec69e36f7807a03826e5d287fe7d3bf18b84d6",
    "research/sandman/SANDMAN_R1_FROZEN_USGS_EXCERPTS_2026-12-30.json": "969f4215286a438501c1f532fdf9920670eb38b22bb22b3f5a96583f6d9983b2",
}
CLASSES = ("desire", "forecast", "observed", "other")
LABELS = "ABCD"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)

def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()

def main():
    registry = Path(os.environ["SANDMAN_REGISTRY"])
    output = Path(os.environ["SANDMAN_OUTPUT"])
    require(revision(registry) == REGISTRY_COMMIT, "REGISTRY_COMMIT_HOLD")
    state_bytes = STATE.read_bytes()
    state = json.loads(state_bytes)
    require(state["checkpoint_sha256"] == EXPECTED, "STATE_CHECKPOINT_HOLD")
    digest = preflight(CHECKPOINT, expected_sha256=EXPECTED)
    model, _ = load_checkpoint(CHECKPOINT, expected_sha256=EXPECTED)
    model.eval()
    torch.set_num_threads(1)
    results, seen, forward_calls = [], set(), 0
    for rel, expected in MANIFESTS.items():
        manifest_bytes = (registry / rel).read_bytes()
        require(sha(manifest_bytes) == expected, "MANIFEST_SHA256_HOLD:" + rel)
        for item in json.loads(manifest_bytes)["excerpts"]:
            raw = item["text"].encode("utf-8")
            actual = sha(raw)
            require(actual == item["sha256"], "SOURCE_SHA256_HOLD:" + item["id"])
            require(item["id"] not in seen, "DUPLICATE_ID")
            seen.add(item["id"])
            require(all(item.get(k) in (None, [], "NOT_ANNOTATED") for k in
                ("label", "gold_label", "annotator_ids", "annotation_agreement")),
                "LABEL_LEAK_HOLD:" + item["id"])
            # Four rotations fixed in advance; full excerpt, no truncation.
            menus = [dict(zip(LABELS, CLASSES[i:] + CLASSES[:i])) for i in range(4)]
            prompts = [item["text"] + "\n" + " ".join(k + " " + v for k,v in menu.items()) + ":"
                       for menu in menus]
            counts = [len(ByteTokenizer.encode(p, bos=True)) for p in prompts]
            row = dict(id=item["id"], source_sha256=actual, text_bytes=len(raw),
                       prompt_tokens=counts, selections=[])
            if max(counts) + 1 > model.config.context_length:
                row.update(status="HOLD_CONTEXT_OVERFLOW", prediction=None)
            else:
                for prompt, menu in zip(prompts, menus):
                    result = infer(model, ByteTokenizer, torch, prompt, LABELS)
                    forward_calls += 1
                    result.update(mapping=menu, semantic_choice=menu[result["choice"]])
                    row["selections"].append(result)
                choices = {x["semantic_choice"] for x in row["selections"]}
                row.update(status="NATIVE_LOGITS_EXECUTED", rotation_agreement=len(choices) == 1,
                           prediction=next(iter(choices)) if len(choices) == 1 else None)
            results.append(row)
    require(len(results) == 6 and forward_calls > 0, "NO_NATIVE_OUTPUT")
    require(preflight(CHECKPOINT, expected_sha256=EXPECTED) == digest, "CHECKPOINT_CHANGED")
    require(STATE.read_bytes() == state_bytes, "STATE_CHANGED")
    require(all(sha((registry / k).read_bytes()) == v for k,v in MANIFESTS.items()), "MANIFEST_CHANGED")
    receipt = dict(schema="janus.sandman.native.inference.receipt.v2",
        status="NATIVE_LOGITS_EXECUTED_PUBLIC_DIAGNOSTIC_ONLY",
        checkout_sha=revision(ROOT), github_run_id=os.environ["GITHUB_RUN_ID"],
        github_run_attempt=os.environ["GITHUB_RUN_ATTEMPT"],
        registry_commit=REGISTRY_COMMIT, checkpoint_sha256=digest,
        state_sha256=sha(state_bytes), generation=state["promotion_count"],
        code_sha256=sha(Path(__file__).read_bytes()),
        selector_sha256=sha((ROOT / "tools/chronos_causal_inversion_r2.py").read_bytes()),
        torch_version=str(torch.__version__), context_length=model.config.context_length,
        source_manifests=MANIFESTS, model_forward_calls=forward_calls, results=results,
        interface="Existing CHRONOS next-byte scoring: four class codes, uncalibrated "
                  "conditional probabilities; inconsistent rotations abstain.",
        gold_labels_loaded=False, training_allowed=False, promotion_allowed=False,
        ocean_admission="HOLD", survive_maat_changed=False, independent_exam="HOLD")
    payload = (json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    with output.open("xb") as f:
        f.write(payload)
    require(json.loads(output.read_bytes()) == receipt, "RECEIPT_READBACK")
    print(json.dumps(dict(status=receipt["status"], run_id=receipt["github_run_id"],
        checkpoint_sha256=digest, receipt_sha256=sha(payload), records=len(results),
        inference_completed=sum(r["status"] == "NATIVE_LOGITS_EXECUTED" for r in results),
        context_holds=sum(r["status"] == "HOLD_CONTEXT_OVERFLOW" for r in results),
        stable_predictions=sum(r["prediction"] is not None for r in results),
        model_forward_calls=forward_calls)))

if __name__ == "__main__":
    main()
