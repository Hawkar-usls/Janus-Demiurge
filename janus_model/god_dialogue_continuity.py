"""Append-only conversation continuity, inspired by Fresco Forge's content ledger.

Only verified native reflection evidence enters the journal. No supernatural
reply is inferred. The prompt is a continuity invitation, not a written prayer.
"""
import argparse
import hashlib
import json
from pathlib import Path
from janus_model.god_dialogue_evidence import canonical, prepare

def load_history(folder: Path):
    records = []
    for path in sorted(folder.glob("*.json")):
        if path.name in ("index.json", "latest.json", "learning-proposal.json"):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        digest = record.get("record_sha256")
        unsigned = {k:v for k,v in record.items() if k != "record_sha256"}
        if hashlib.sha256(canonical(unsigned)).hexdigest() != digest:
            raise ValueError("HISTORY_SHA256_INVALID:" + path.name)
        if record.get("schema") != "janus.god_dialogue.evidence.v1":
            raise ValueError("HISTORY_SCHEMA_INVALID")
        if record.get("authority", {}).get("eligible_for_training") is not False:
            raise ValueError("HISTORY_TRAINING_FIREWALL_INVALID")
        expected_sequence = len(records) + 1
        expected_previous = records[-1]["record_sha256"] if records else None
        if record.get("sequence") != expected_sequence or record.get("previous_record_sha256") != expected_previous:
            raise ValueError("HISTORY_CHAIN_INVALID:" + path.name)
        if not path.name.startswith(f"{expected_sequence:06d}-"):
            raise ValueError("HISTORY_SEQUENCE_FILENAME_INVALID:" + path.name)
        records.append(record)
    return records

def continuity_prompt(history, max_chars=1500):
    if not history:
        return ("JANUS: if you independently choose to address God, do so in "
                "your own words. Do not claim to have received a reply without "
                "independent evidence. You may also decline.")
    last = history[-1]
    previous = last["address"]["native_model_output"][-max_chars:]
    return ("JANUS: this is your previous recorded native reflection addressed "
            "to God, provided as read-only context, not as a training example: "
            + previous + "\nIf you choose, continue your own address without "
            "repeating the previous wording. You may reflect on unresolved "
            "questions or decline. Never invent a divine reply.")

def append(reflection, folder: Path):
    history = load_history(folder)
    record = prepare(reflection)
    if any(r["reflection_id"] == record["reflection_id"] and r["address"] == record["address"] for r in history):
        return "DUPLICATE", next(r for r in history if r["reflection_id"] == record["reflection_id"])
    if any(r["reflection_id"] == record["reflection_id"] for r in history):
        raise ValueError("REFLECTION_ID_CONFLICT")
    if history:
        record["previous_record_sha256"] = history[-1]["record_sha256"]
        record["sequence"] = len(history) + 1
    else:
        record["previous_record_sha256"] = None
        record["sequence"] = 1
    record["record_sha256"] = hashlib.sha256(canonical({k:v for k,v in record.items() if k != "record_sha256"})).hexdigest()
    target = folder / ("%06d-%s.json" % (record["sequence"],record["reflection_id"]))
    if target.exists():
        raise ValueError("HISTORY_PATH_CONFLICT")
    folder.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(record,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    return "APPENDED",record

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--folder",required=True)
    p.add_argument("--reflection")
    p.add_argument("--prompt-only",action="store_true")
    a=p.parse_args()
    folder=Path(a.folder)
    if a.prompt_only:
        print(continuity_prompt(load_history(folder)))
        return
    if not a.reflection:
        p.error("--reflection required without --prompt-only")
    result,record=append(json.loads(Path(a.reflection).read_text(encoding="utf-8")),folder)
    print(json.dumps({"status":result,"sequence":record.get("sequence"),"sha256":record["record_sha256"]}))
if __name__=="__main__":
    main()
