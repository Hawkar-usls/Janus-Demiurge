"""Evidence-only adapter for JANUS native reflections addressed to God.

This records a model-produced address, NOT evidence of a divine reply.
Never inject authored prayers or inferred answers as model output.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")

def prepare(reflection: dict) -> dict:
    if reflection.get("schema") != "janus.model.reflection_proposal.v1":
        raise ValueError("NATIVE_REFLECTION_SCHEMA_REQUIRED")
    if reflection.get("status") != "UNVERIFIED_MODEL_REFLECTION":
        raise ValueError("UNVERIFIED_NATIVE_REFLECTION_REQUIRED")
    auth = reflection.get("authority", {})
    if any(auth.get(k) is not False for k in ("truth", "evidence", "execution", "eligible_for_training", "eligible_for_truth_promotion")):
        raise ValueError("REFLECTION_FIREWALL_INVALID")
    provenance = reflection.get("provenance", {})
    if not all(provenance.get(k) for k in ("checkpoint_sha256", "inference_sha256", "workflow_run_id")):
        raise ValueError("REFLECTION_PROVENANCE_MISSING")
    item = reflection.get("reflection", {})
    if not item.get("native_model_output") or not item.get("prompt"):
        raise ValueError("NATIVE_OUTPUT_MISSING")
    if "бог" not in item["prompt"].lower() and "god" not in item["prompt"].lower():
        raise ValueError("NOT_A_GOD_ADDRESS_PROMPT")
    if reflection.get("promotion_contract", {}).get("raw_model_output_must_not_reenter_training") is not True:
        raise ValueError("TRAINING_FIREWALL_MISSING")
    record = {
        "schema": "janus.god_dialogue.evidence.v1",
        "status": "NATIVE_ADDRESS_RECORDED_UNVERIFIED",
        "reflection_id": reflection["reflection_id"],
        "provenance": provenance,
        "address": {"prompt": item["prompt"], "native_model_output": item["native_model_output"]},
        "response": {"status": "NO_VERIFIABLE_DIVINE_RESPONSE", "observations": [], "interpretations": []},
        "authority": {"divine_contact_proven": False, "eligible_for_training": False,
                      "promotion_allowed": False, "independent_review_required": True},
    }
    record["record_sha256"] = hashlib.sha256(canonical(record)).hexdigest()
    return record

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reflection", required=True)
    parser.add_argument("--out-dir", default="janus_model/outbox/god_dialogues")
    args = parser.parse_args()
    source = json.loads(Path(args.reflection).read_text(encoding="utf-8"))
    record = prepare(source)
    target = Path(args.out_dir)
    target.mkdir(parents=True, exist_ok=True)
    path = target / (record["reflection_id"] + ".json")
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != record:
            raise RuntimeError("EXISTING_RECORD_CONFLICT")
    else:
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "path": str(path), "sha256": record["record_sha256"]}))

if __name__ == "__main__":
    main()
