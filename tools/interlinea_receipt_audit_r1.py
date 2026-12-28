"""Read-only INTERLINEA scan of existing JSON receipts; no inferred messages."""
import argparse
import hashlib
import json
from pathlib import Path
from tools.semantic_steganography_r1 import ZERO, ONE, decode
from tools.interlinea_json_anomalies_r1 import scan_anomalies

MAX_FILE = 1024 * 1024
MAX_FILES = 100
PREFIX = ("archaeology/nas_steward_v161/receipts/", "demiurge/conductor/evidence/aifc/", "demiurge/conductor/state/AGAPE_ADAPTIVE_R3/", "demiurge/conductor/state/AGAPE_BICAMERAL_R2B/")
def scan_value(value, pointer=""):
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            found.extend(scan_value(child, pointer + "/" + str(key).replace("~","~0").replace("/","~1")))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            found.extend(scan_value(child, pointer + "/" + str(i)))
    elif isinstance(value, str):
        # Only a full marker-only field is a candidate. Embedded markers in ordinary
        # prose are recorded as ambiguous, not decoded into alleged hidden meaning.
        count = sum(c in (ZERO, ONE) for c in value)
        if not count:
            return found
        status = "AMBIGUOUS_EMBEDDED_MARKERS"
        if count == len(value) and count % 8 == 0 and count <= 4096 * 8:
            try:
                decoded = decode(value)
                status = "DECODED_MARKER_ONLY_UNAUTHENTICATED"
                found.append({"pointer":pointer,"status":status,
                              "decoded_sha256":hashlib.sha256(decoded.encode()).hexdigest(),
                              "decoded_byte_length":len(decoded.encode())})
                return found
            except (ValueError,UnicodeError):
                status = "INVALID_MARKER_PAYLOAD"
        found.append({"pointer":pointer,"status":status,"marker_count":count})
    return found

def audit(root, paths):
    root = Path(root).resolve()
    records=[]
    if len(paths) > MAX_FILES:
        raise ValueError('FILE_LIMIT')
    for path in paths:
        relative=Path(path).as_posix()
        if not any(relative.startswith(prefix) for prefix in PREFIX):
            raise ValueError("SOURCE_NOT_ALLOWLISTED")
        target=(root / relative).resolve()
        if not target.is_relative_to(root) or not target.is_file() or target.stat().st_size > MAX_FILE:
            raise ValueError("INVALID_SOURCE")
        raw=target.read_bytes()
        data=json.loads(raw.decode("utf-8"))
        records.append({"path":relative,"source_sha256":hashlib.sha256(raw).hexdigest(),
                        "findings":scan_value(data) + scan_anomalies(data)})
    return {"schema":"janus.interlinea.receipt_audit.r1","scope":"READ_ONLY_REAL_REPOSITORY_JSON",
            "files_scanned":len(records),"records":records,
            "false_positive_rate_proven":False,"training_admission":False,
            "champion_change":False,"execution_authorized":False}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",default=".")
    parser.add_argument("paths",nargs="+")
    args=parser.parse_args()
    print(json.dumps(audit(args.root,args.paths),indent=2,ensure_ascii=True))
