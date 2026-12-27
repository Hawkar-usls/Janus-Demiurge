"""Read-only TACHYON -> CORTEX -> Desert Rose transport contract probe.

These are named relay stages, NOT integrations with live agent runtimes.
"""
import hashlib
import json
from tools.semantic_steganography_r1 import encode, decode

STAGES = ("TACHYON", "CORTEX", "DESERT_ROSE")

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def relay(message: str = "TACHYON: HOLD") -> dict:
    original = message.encode("utf-8")
    markers = encode(message)
    wire = markers.encode("utf-8")
    expected_wire = sha(wire)
    expected_source = sha(original)
    receipts = []
    for i, stage in enumerate(STAGES):
        # Boundary: serialize and parse as JSON to detect escaped-marker handling.
        envelope = json.loads(json.dumps({"channel": "SHADOW_READ_ONLY", "payload": markers}, ensure_ascii=True))
        received = envelope["payload"]
        recovered = decode(received)
        passed = sha(received.encode("utf-8")) == expected_wire and sha(recovered.encode("utf-8")) == expected_source
        receipts.append({"stage": stage, "hop": i, "wire_sha256": sha(received.encode("utf-8")),
                         "source_sha256": sha(recovered.encode("utf-8")),
                         "roundtrip_pass": passed, "instruction_authority": "NONE"})
        if not passed:
            raise ValueError("relay integrity failure at " + stage)
        markers = received
    return {"schema": "janus.semantic_relay.r1", "status": "SHADOW_READ_ONLY",
            "integration_scope": "IN_PROCESS_STAGE_SIMULATION_NOT_LIVE_AGENT_DELIVERY",
            "source_sha256": expected_source, "wire_sha256": expected_wire,
            "receipts": receipts, "all_hops_pass": all(x["roundtrip_pass"] for x in receipts),
            "training_admission": False, "champion_change": False}

if __name__ == "__main__":
    print(json.dumps(relay(), indent=2))
