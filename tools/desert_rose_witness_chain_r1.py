"""Fail-closed chain of independently captured Desert Rose witness receipts.
Only verified raw bytes enter chain. No training authority.
"""
import argparse
import hashlib
import json
from pathlib import Path

SCHEMA="janus.desert_rose.witness_chain.r1"
WITNESS="janus.desert_rose.github_poll_witness.r1"
def digest(b): return hashlib.sha256(b).hexdigest()
def canonical(obj): return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def validate(receipt,raw):
    if receipt.get("schema")!=WITNESS or receipt.get("raw_response_sha256")!=digest(raw) or receipt.get("raw_response_bytes")!=len(raw):
        raise ValueError("RAW_RECEIPT_MISMATCH")
    payload=json.loads(raw)
    if payload.get("id")!=receipt.get("run_id") or payload.get("repository",{}).get("full_name")!="Hawkar-usls/Janus-Demiurge":
        raise ValueError("SOURCE_IDENTITY")
    if payload.get("status")!=receipt.get("status"):
        raise ValueError("STATUS_MISMATCH")
    if receipt.get("training_admission") is not False or receipt.get("causal_inference")!="NONE":
        raise ValueError("AUTHORITY_ESCALATION")
    if not receipt.get("request_started_utc") or not receipt.get("response_received_utc"):
        raise ValueError("MISSING_POLL_CLOCKS")
def extend(previous,receipt,raw):
    validate(receipt,raw)
    if previous is not None:
        if previous.get("schema")!=SCHEMA or previous.get("chain_sha256")!=digest(canonical({k:v for k,v in previous.items() if k!="chain_sha256"})):
            raise ValueError("PREVIOUS_CHAIN_INVALID")
        if previous.get("run_id")!=receipt["run_id"]:
            raise ValueError("RUN_ID_CHANGED")
        if previous.get("last_poll_received_utc","")>=receipt["request_started_utc"]:
            raise ValueError("NON_MONOTONIC_POLLS")
    entry={"schema":SCHEMA,"run_id":receipt["run_id"],
        "sequence":previous["sequence"]+1 if previous else 1,
        "parent_chain_sha256":previous["chain_sha256"] if previous else None,
        "raw_response_sha256":receipt["raw_response_sha256"],
        "status":receipt["status"],
        "last_poll_received_utc":receipt["response_received_utc"],
        "transition_window_utc":{"after":previous["last_poll_received_utc"],"at_or_before":receipt["response_received_utc"]} if previous and previous["status"]!=receipt["status"] else None,
        "claim_status":"RETROCAUSALITY_UNPROVEN","training_admission":False}
    entry["chain_sha256"]=digest(canonical(entry))
    return entry
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--previous",type=Path)
    p.add_argument("--previous-sha256")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if bool(a.previous)!=bool(a.previous_sha256):raise ValueError("EXPLICIT_PARENT_REQUIRED")
    previous=None
    if a.previous:
        b=a.previous.read_bytes()
        if digest(b)!=a.previous_sha256:raise ValueError("PARENT_BYTES_MISMATCH")
        previous=json.loads(b)
    result=extend(previous,json.loads(a.receipt.read_bytes()),a.raw.read_bytes())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf8") as f:json.dump(result,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
