"""Read-only, deterministic Unicode marker codec. Not encryption or authority."""
import hashlib
import json

ZERO = "\u200b"
ONE = "\u200c"
MAX_BYTES = 4096

def encode(message: str) -> str:
    data = message.encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ValueError("payload too large")
    return "".join(ONE if (byte >> shift) & 1 else ZERO for byte in data for shift in range(7, -1, -1))

def decode(markers: str) -> str:
    if len(markers) % 8 or len(markers) > MAX_BYTES * 8:
        raise ValueError("invalid marker length")
    if any(char not in (ZERO, ONE) for char in markers):
        raise ValueError("unexpected marker")
    data = bytes(int("".join("1" if x == ONE else "0" for x in markers[i:i+8]), 2) for i in range(0, len(markers), 8))
    return data.decode("utf-8", errors="strict")

def receipt(message: str) -> dict:
    encoded = encode(message)
    recovered = decode(encoded)
    return {"schema": "janus.semantic_steganography.r1", "status": "SHADOW_READ_ONLY",
            "byte_length": len(message.encode("utf-8")), "marker_length": len(encoded),
            "source_sha256": hashlib.sha256(message.encode("utf-8")).hexdigest(),
            "encoded_sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
            "roundtrip_pass": recovered == message,
            "instruction_authority": "NONE", "training_admission": False,
            "champion_change": False}

if __name__ == "__main__":
    print(json.dumps(receipt("TACHYON: HOLD"), indent=2))
