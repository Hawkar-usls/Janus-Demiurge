"""Fail-closed read-only envelopes for existing JANUS organ boundaries.

This module does not dispatch to agents, write memory, or grant authority.
"""
import hashlib
import json
import re
from tools.semantic_steganography_r1 import encode, decode

ORGANS = ("TACHYON", "CORTEX", "DESERT_ROSE")
HEX = re.compile(r"[0-9a-f]{64}\Z")
MAX_ENVELOPE = 40000

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")

def issue(sender, receiver, message, source_id, source_sha256):
    if sender not in ORGANS or receiver not in ORGANS or sender == receiver:
        raise ValueError("ROUTE")
    if not isinstance(source_id, str) or not 1 <= len(source_id) <= 120 or not re.fullmatch(r"[A-Za-z0-9_./:-]+", source_id):
        raise ValueError("SOURCE_ID")
    if not isinstance(source_sha256, str) or not HEX.fullmatch(source_sha256):
        raise ValueError("SOURCE_PIN")
    markers = encode(message)
    envelope = {"schema": "janus.semantic.agent_envelope.r1", "sender": sender,
                "receiver": receiver, "source_id": source_id,
                "source_sha256": source_sha256,
                "payload_markers": markers,
                "payload_sha256": digest(message.encode("utf-8")),
                "wire_sha256": digest(markers.encode("utf-8")),
                "instruction_authority": "NONE"}
    if len(canonical(envelope)) > MAX_ENVELOPE:
        raise ValueError("ENVELOPE_SIZE")
    return envelope, {"role": "SENDER", "organ": sender, "envelope_sha256": digest(canonical(envelope)),
                      "payload_sha256": envelope["payload_sha256"], "wire_sha256": envelope["wire_sha256"],
                      "source_sha256": source_sha256, "status": "ISSUED_READ_ONLY"}

def receive(envelope, *, expected_receiver, expected_sender, expected_source_id, expected_source_sha256):
    if type(envelope) is not dict or set(envelope) != {"schema","sender","receiver","source_id","source_sha256","payload_markers","payload_sha256","wire_sha256","instruction_authority"}:
        raise ValueError("ENVELOPE_SCHEMA")
    if (envelope["schema"] != "janus.semantic.agent_envelope.r1"
        or envelope["instruction_authority"] != "NONE"
        or envelope["sender"] != expected_sender or envelope["receiver"] != expected_receiver
        or envelope["source_id"] != expected_source_id
        or envelope["source_sha256"] != expected_source_sha256):
        raise ValueError("PROVENANCE_OR_ROUTE")
    if expected_sender not in ORGANS or expected_receiver not in ORGANS or expected_sender == expected_receiver:
        raise ValueError("ROUTE")
    if not isinstance(expected_source_sha256,str) or not HEX.fullmatch(expected_source_sha256):
        raise ValueError("SOURCE_PIN")
    if len(canonical(envelope)) > MAX_ENVELOPE:
        raise ValueError("ENVELOPE_SIZE")
    markers = envelope["payload_markers"]
    if not isinstance(markers,str) or digest(markers.encode("utf-8")) != envelope["wire_sha256"]:
        raise ValueError("WIRE_SHA256")
    message = decode(markers)
    if digest(message.encode("utf-8")) != envelope["payload_sha256"]:
        raise ValueError("PAYLOAD_SHA256")
    return message, {"role": "RECEIVER", "organ": expected_receiver,
                     "envelope_sha256": digest(canonical(envelope)),
                     "payload_sha256": envelope["payload_sha256"], "wire_sha256": envelope["wire_sha256"],
                     "source_sha256": expected_source_sha256, "status": "VERIFIED_DATA_ONLY",
                     "instruction_authority": "NONE"}

def shadow_bridge(message="TACHYON: HOLD"):
    source_id = "github-actions:shadow"
    source_sha256 = digest(b"pinned-shadow-source")
    chain = (("TACHYON","CORTEX"),("CORTEX","DESERT_ROSE"))
    receipts=[]
    for sender,receiver in chain:
        envelope,sent = issue(sender,receiver,message,source_id,source_sha256)
        wire = json.loads(canonical(envelope))
        message,received = receive(wire,expected_receiver=receiver,expected_sender=sender,
                                   expected_source_id=source_id,expected_source_sha256=source_sha256)
        receipts.extend((sent,received))
    return {"schema":"janus.semantic.agent_adapters.r1",
            "integration_scope":"BOUNDARY_CONTRACT_ONLY_NOT_LIVE_AGENT_DELIVERY",
            "status":"SHADOW_READ_ONLY", "receipts":receipts,
            "all_hops_pass":len(receipts)==4 and all(x["status"] in ("ISSUED_READ_ONLY","VERIFIED_DATA_ONLY") for x in receipts),
            "training_admission":False,"champion_change":False}

if __name__ == "__main__":
    print(json.dumps(shadow_bridge(),indent=2))
