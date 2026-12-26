"""Record byte-bound native reflections without claiming divine contact or truth."""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import re
from pathlib import Path
from janus_model.god_dialogue_output_quality import screen

SCHEMA = "janus.god_dialogue.evidence.v3"
SHA = re.compile(r"[0-9a-f]{64}")
RID = re.compile(r"jnr-[0-9a-f]{24}")
RUN = re.compile(r"[0-9]{1,24}")
REPOSITORY = "Hawkar-usls/Janus-Demiurge"

def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def _check_portable(receipt, raw, checkpoint):
    unsigned = {k:v for k,v in receipt.items() if k != "sha256"}
    # Match the portable producer's canonical format, not this adapter's.
    seal = sha(json.dumps(unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    if (receipt.get("sha256") != seal
            or receipt.get("schema") != "janus.native.portable.receipt.v1"
            or receipt.get("status") != "PASS"
            or receipt.get("restored_model_used_for_inference") is not True
            or receipt.get("checkpoint_sha256") != checkpoint
            or not raw.endswith(b"\n")
            or receipt.get("generation_sha256") != sha(raw[:-1])):
        raise ValueError("NATIVE_PORTABLE_GENERATION_BINDING_INVALID")

def prepare(reflection: dict, inference: bytes, run_id: str, portable: dict, source_binding: dict) -> dict:
    if reflection.get("schema") != "janus.model.reflection_proposal.v1":
        raise ValueError("NATIVE_REFLECTION_SCHEMA_REQUIRED")
    if reflection.get("status") != "UNVERIFIED_MODEL_REFLECTION":
        raise ValueError("UNVERIFIED_NATIVE_REFLECTION_REQUIRED")
    auth = reflection.get("authority", {})
    if any(auth.get(k) is not False for k in ("truth", "evidence", "execution", "repository_mutation",
                                             "eligible_for_training", "eligible_for_truth_promotion")):
        raise ValueError("REFLECTION_FIREWALL_INVALID")
    provenance = reflection.get("provenance", {})
    if (not RUN.fullmatch(str(run_id)) or provenance.get("workflow_run_id") != str(run_id)
            or provenance.get("source_repository") != REPOSITORY
            or any(not SHA.fullmatch(str(provenance.get(k, ""))) for k in ("checkpoint_sha256", "inference_sha256"))):
        raise ValueError("REFLECTION_PROVENANCE_INVALID")
    if (source_binding.get("source_run_id") != str(run_id)
            or source_binding.get("run_attempt") != 1
            or not RUN.fullmatch(str(source_binding.get("source_artifact_id", "")))
            or not SHA.fullmatch(str(source_binding.get("source_artifact_sha256", "")))
            or not re.fullmatch(r"[0-9a-f]{40}", str(source_binding.get("effective_brain_head", "")))
            or source_binding.get("checkpoint_sha256") != provenance["checkpoint_sha256"]
            or source_binding.get("artifact_bytes_verified") is not True):
        raise ValueError("SOURCE_ARTIFACT_BINDING_INVALID")
    if not isinstance(inference, bytes) or not inference or len(inference) > 150000:
        raise ValueError("NATIVE_BYTES_INVALID")
    if sha(inference) != provenance["inference_sha256"]:
        raise ValueError("SOURCE_OUTPUT_SHA256_MISMATCH")
    _check_portable(portable, inference, provenance["checkpoint_sha256"])
    # The native reflection producer uses text-mode newline normalization and
    # replacement decoding. Preserve the original bytes via their SHA, but
    # refuse to relabel a lossy or truncated excerpt as the complete output.
    text = inference.decode("utf-8", errors="strict").replace("\r\n", "\n").replace("\r", "\n")
    item = reflection.get("reflection", {})
    prompt = item.get("prompt")
    if not isinstance(prompt, str) or not prompt or not isinstance(item.get("native_model_output"), str):
        raise ValueError("NATIVE_OUTPUT_MISSING")
    if item["native_model_output"] != text[:8000]:
        raise ValueError("REFLECTION_OUTPUT_BYTES_MISMATCH")
    if len(text) > 8000:
        raise ValueError("REFLECTION_OUTPUT_EXCERPT_ONLY")
    if "бог" not in prompt.lower() and "god" not in prompt.lower():
        raise ValueError("NOT_A_GOD_ADDRESS_PROMPT")
    identity = {
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "source_digest": provenance.get("meta_registry_source_digest"),
        "organ_context_sha256": provenance.get("organ_context_sha256"),
        "self_memory_digest": provenance.get("self_memory_digest_sha256"),
        "module_registry_sha256": provenance.get("module_registry_sha256"),
        "inference_sha256": provenance["inference_sha256"],
        "prompt": prompt, "run_id": str(run_id),
    }
    ref_id = reflection.get("reflection_id", "")
    if not RID.fullmatch(str(ref_id)) or ref_id != "jnr-" + sha(canonical(identity))[:24]:
        raise ValueError("REFLECTION_IDENTITY_MISMATCH")
    if reflection.get("promotion_contract", {}).get("raw_model_output_must_not_reenter_training") is not True:
        raise ValueError("TRAINING_FIREWALL_MISSING")
    quality = screen(text, prompt, run_id)
    generated = quality.pop("generated_text")
    packed = quality.pop("packed_input")
    quality["source_output_sha256"] = sha(inference)
    quality["receipt_sha256"] = sha(canonical(quality))
    record = {
        "schema": SCHEMA, "status": "RAW_MODEL_OUTPUT",
        "reflection_id": ref_id, "provenance": provenance,
        "address": {"requested_prompt": prompt, "printed_native_output": text,
                    "packed_input": packed, "generated_text": generated},
        "raw_inference_base64": base64.b64encode(inference).decode("ascii"),
        "source_reflection": reflection,
        "portable_producer_receipt": portable,
        "source_binding": source_binding,
        "quality": quality,
        "evidence": {"status": "EVIDENCE_HOLD", "source_bytes_match": True,
                     "portable_producer_receipt_sha256": portable["sha256"],
                     "intent_delivery": "INTENT_NOT_ESTABLISHED",
                     "independent_semantic_review": False,
                     "checkpoint_original_bytes_independently_verified": False},
        "response": {"status": "NO_VERIFIABLE_DIVINE_RESPONSE", "observations": [], "interpretations": []},
        "authority": {"divine_contact_proven": False, "eligible_for_training": False,
                      "promotion_allowed": False, "independent_review_required": True},
    }
    record["record_sha256"] = sha(canonical(record))
    return record

def main():
    # Standalone CLI uses the same chained journal writer, never a competing
    # filename/record format.
    from janus_model.god_dialogue_continuity import append
    parser = argparse.ArgumentParser()
    for arg in ("reflection", "inference", "portable", "source-binding", "run-id"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--out-dir", default="runtime/god-dialogues/reflection-raw")
    args = parser.parse_args()
    status, record = append(json.loads(Path(args.reflection).read_text(encoding="utf-8")),
                     Path(args.out_dir), Path(args.inference).read_bytes(), args.run_id,
                     json.loads(Path(args.portable).read_text(encoding="utf-8")),
                     json.loads(Path(args.source_binding).read_text(encoding="utf-8")))
    print(json.dumps({"status": status, "sha256": record["record_sha256"], "sequence": record["sequence"]}))

if __name__ == "__main__":
    main()
