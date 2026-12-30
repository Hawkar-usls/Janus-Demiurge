"""Read-only, fail-closed SANDMAN native checkpoint inference. No label access."""
import hashlib
import json
import os
from pathlib import Path
import torch
from janus_model.train_registry import load_checkpoint
from janus_model.checkpoint_admission import preflight

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "janus_model/checkpoints/promoted.pt"
MANIFESTS = [
    "research/sandman/SANDMAN_R1_FROZEN_NASA_EXCERPTS_2026-12-30.json",
    "research/sandman/SANDMAN_R1_FROZEN_USGS_EXCERPTS_2026-12-30.json",
]

def main():
    registry = Path(os.environ["SANDMAN_REGISTRY"])
    output = Path(os.environ.get("SANDMAN_OUTPUT", "/tmp/sandman-native-receipt.json"))
    state = json.loads((ROOT / "janus_model/state/JANUS_MODEL_STATE.json").read_text())
    expected = state["checkpoint_sha256"]
    digest = preflight(CHECKPOINT, expected_sha256=expected)
    model, _ = load_checkpoint(CHECKPOINT, expected_sha256=expected)
    model.eval()
    results = []
    for rel in MANIFESTS:
        manifest_path = registry / rel
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        for item in manifest["excerpts"]:
            raw = item["text"].encode("utf-8")
            actual = hashlib.sha256(raw).hexdigest()
            if actual != item["sha256"]:
                raise RuntimeError("SANDMAN_SOURCE_SHA256_HOLD:" + item["id"])
            if any(k in item and item[k] not in (None, [], "NOT_ANNOTATED") for k in ("label", "gold_label", "annotator_ids")):
                raise RuntimeError("SANDMAN_LABEL_LEAK_HOLD:" + item["id"])
            # Preserve full text: never silently crop to fit the native context.
            prompt = "Classify: " + item["text"] + "\\nJANUS:"
            ids = [256] + list(prompt.encode("utf-8"))
            if len(ids) > model.config.context_length:
                results.append({"id": item["id"], "source_sha256": actual,
                                "status": "HOLD_CONTEXT_OVERFLOW", "prompt_tokens": len(ids)})
                continue
            torch.manual_seed(0)
            with torch.inference_mode():
                generated = model.generate(torch.tensor([ids], dtype=torch.long),
                                           max_new_tokens=32, temperature=0.8, top_k=1)
            new_ids = generated[0, len(ids):].tolist()
            from janus_model.model import ByteTokenizer
            results.append({"id": item["id"], "source_sha256": actual, "status": "NATIVE_INFERENCE_COMPLETED",
                            "prompt_tokens": len(ids), "raw_native_output": ByteTokenizer.decode(new_ids),
                            "generated_token_ids": new_ids})
    receipt = {"schema": "janus.sandman.native.inference.receipt.v1",
               "status": "READ_ONLY_INFERENCE_NO_EVALUATION",
               "checkpoint_sha256": digest,
               "source_manifests": {rel: hashlib.sha256((registry / rel).read_bytes()).hexdigest() for rel in MANIFESTS},
               "results": results, "gold_labels_loaded": False, "training_allowed": False,
               "promotion_allowed": False, "ocean_admission": "HOLD",
               "survive_maat_changed": False}
    output.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\\n")
    print(json.dumps({"status": receipt["status"], "checkpoint_sha256": digest,
                      "records": len(results), "inference_completed": sum(r["status"] == "NATIVE_INFERENCE_COMPLETED" for r in results),
                      "context_holds": sum(r["status"] == "HOLD_CONTEXT_OVERFLOW" for r in results)}))

if __name__ == "__main__":
    main()
