"""Ocean confluence of existing JANUS receipts: read-only, fail-closed, no learning."""
import argparse
import hashlib
import json
from pathlib import Path

ROLES = ("river_confluence", "ocean_registry_bridge", "generation_controller",
         "native_anchor", "survive", "independent_maat")
LIMIT = 2_000_000


def collect(inputs):
    records = []
    for role, path in inputs:
        if role not in ROLES:
            raise ValueError("UNKNOWN_ROLE")
        p = Path(path)
        raw = p.read_bytes()
        if not raw or len(raw) > LIMIT:
            raise ValueError("RECEIPT_SIZE")
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("RECEIPT_OBJECT")
        records.append({"role": role, "path": str(p),
                        "bytes_sha256": hashlib.sha256(raw).hexdigest(),
                        "source_schema": obj.get("schema"),
                        "reported_status": obj.get("status", obj.get("decision", obj.get("maat_status", "UNKNOWN"))),
                        "survive_status": obj.get("survive_status"),
                        "maat_status": obj.get("maat_status"),
                        "candidate_sha256": obj.get("candidate_sha256")})
    return {"schema": "janus.ocean.existing_receipt_confluence.r1",
            "status": "OBSERVATION_ONLY", "sources": records,
            "source_count": len(records), "training_authorized": False,
            "promotion_authority": False, "new_scheduler": False,
            "independent_exam": False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--receipt", nargs=2, action="append", metavar=("ROLE", "PATH"),
                   required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    result = collect(args.receipt)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
