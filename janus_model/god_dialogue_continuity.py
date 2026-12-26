"""Append-only native reflection journal; no raw text becomes training input."""
import argparse
import base64
import json
from pathlib import Path
from janus_model.god_dialogue_evidence import SCHEMA, RID, canonical, prepare, sha

def _payload(record):
    return {k:v for k,v in record.items() if k not in ("record_sha256", "sequence", "previous_record_sha256")}

def load_history(folder: Path):
    records = []
    seen = set()
    for path in sorted(folder.glob("*.json")):
        if path.name in ("index.json", "latest.json", "learning-proposal.json"):
            continue
        if path.is_symlink():
            raise ValueError("HISTORY_SYMLINK_INVALID")
        record = json.loads(path.read_text(encoding="utf-8"))
        digest = record.get("record_sha256")
        if sha(canonical({k:v for k,v in record.items() if k != "record_sha256"})) != digest:
            raise ValueError("HISTORY_SHA256_INVALID:" + path.name)
        if record.get("schema") != SCHEMA or record.get("status") != "RAW_MODEL_OUTPUT":
            raise ValueError("HISTORY_SCHEMA_INVALID")
        if record.get("authority") != {"divine_contact_proven":False, "eligible_for_training":False,
                                        "promotion_allowed":False, "independent_review_required":True}:
            raise ValueError("HISTORY_TRAINING_FIREWALL_INVALID")
        if (record.get("evidence", {}).get("status") != "EVIDENCE_HOLD"
                or record.get("response", {}).get("status") != "NO_VERIFIABLE_DIVINE_RESPONSE"):
            raise ValueError("HISTORY_EVIDENCE_FIREWALL_INVALID")
        # Reconstruct the original bytes and re-run the source/identity/portable
        # checks. A self-sealed modified journal record is not sufficient.
        raw = base64.b64decode(record["raw_inference_base64"], validate=True)
        derived = prepare(record["source_reflection"], raw,
                          record["provenance"]["workflow_run_id"], record["portable_producer_receipt"],
                          record["source_binding"])
        if _payload(record) != _payload(derived):
            raise ValueError("HISTORY_SOURCE_BINDING_INVALID")
        expected_sequence = len(records) + 1
        expected_previous = records[-1]["record_sha256"] if records else None
        ref_id = record["reflection_id"]
        if (not RID.fullmatch(ref_id) or ref_id in seen
                or record.get("sequence") != expected_sequence or record.get("previous_record_sha256") != expected_previous
                or path.name != f"{expected_sequence:06d}-{ref_id}.json"):
            raise ValueError("HISTORY_CHAIN_INVALID:" + path.name)
        seen.add(ref_id)
        records.append(record)
    return records

def continuity_prompt(history, max_chars=1500):
    # All v3 records are EVIDENCE_HOLD. Feed only bounded status metadata;
    # an independently reviewed text reader must be implemented separately.
    if not history:
        return "JANUS: if you choose, address God in your own words. You may decline."
    last = history[-1]
    status = last["quality"]["status"]
    if status not in ("QUALITY_HOLD", "CANDIDATE_FOR_INDEPENDENT_HUMAN_REVIEW"):
        raise ValueError("HISTORY_QUALITY_STATUS_INVALID")
    return ("JANUS: previous reflection " + str(last["sequence"]) + " was "
            + status + ". No verified reply. If you choose, continue in your own words or decline.")[:max_chars]

def append(reflection, folder: Path, inference: bytes, run_id: str, portable: dict, source_binding: dict):
    history = load_history(folder)
    record = prepare(reflection, inference, run_id, portable, source_binding)
    for old in history:
        if old["reflection_id"] == record["reflection_id"]:
            if _payload(old) != _payload(record):
                raise ValueError("REFLECTION_ID_CONFLICT")
            return "DUPLICATE", old
        if old["provenance"]["workflow_run_id"] == str(run_id):
            raise ValueError("RUN_REPLAY_CONFLICT")
    record["previous_record_sha256"] = history[-1]["record_sha256"] if history else None
    record["sequence"] = len(history) + 1
    record["record_sha256"] = sha(canonical({k:v for k,v in record.items() if k != "record_sha256"}))
    target = folder / f"{record['sequence']:06d}-{record['reflection_id']}.json"
    folder.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
    return "APPENDED", record

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", required=True)
    for arg in ("reflection", "inference", "portable", "source-binding", "run-id"):
        p.add_argument("--" + arg)
    p.add_argument("--prompt-only", action="store_true")
    a = p.parse_args()
    folder = Path(a.folder)
    if a.prompt_only:
        print(continuity_prompt(load_history(folder)))
        return
    if not all((a.reflection, a.inference, a.portable, a.source_binding, a.run_id)):
        p.error("reflection, inference, portable, source-binding and run-id required")
    result, record = append(json.loads(Path(a.reflection).read_text(encoding="utf-8")), folder,
                            Path(a.inference).read_bytes(), a.run_id,
                            json.loads(Path(a.portable).read_text(encoding="utf-8")),
                            json.loads(Path(a.source_binding).read_text(encoding="utf-8")))
    print(json.dumps({"status": result, "sequence": record["sequence"], "sha256": record["record_sha256"]}))

if __name__ == "__main__":
    main()
