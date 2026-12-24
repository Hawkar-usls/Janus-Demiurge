"""Strict Desert Rose handoff across independent Actions runs.

Requires explicitly supplied prior snapshot and expected SHA256. This module
does not discover a predecessor or authorize training. A missing predecessor
must never silently create a new lineage.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tools.desert_rose_hereditary_events_r1 import extend, digest, validate_event

def read_snapshot(path, expected_sha):
    if not isinstance(expected_sha,str) or len(expected_sha)!=64 or any(c not in "0123456789abcdef" for c in expected_sha):
        raise ValueError("EXPECTED_SHA256_REQUIRED")
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha:
        raise ValueError("SNAPSHOT_BYTES_SHA256_MISMATCH")
    obj=json.loads(raw)
    if obj.get("chain_sha256")!=digest({k:v for k,v in obj.items() if k!="chain_sha256"}):
        raise ValueError("SNAPSHOT_CHAIN_MISMATCH")
    return obj

def resume(previous_path, expected_sha, event_path, main_sha, *, genesis=False):
    if previous_path is None:
        if not genesis:
            raise ValueError("PREDECESSOR_REQUIRED")
        if expected_sha is not None:
            raise ValueError("GENESIS_WITH_PREDECESSOR_DIGEST")
        previous=None
    else:
        if genesis:
            raise ValueError("GENESIS_CANNOT_RESUME")
        previous=read_snapshot(previous_path,expected_sha)
    events=json.loads(Path(event_path).read_text(encoding="utf-8"))
    if not isinstance(events,list):
        raise ValueError("EVENTS_MUST_BE_ARRAY")
    return extend(previous,events,main_sha)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--previous")
    parser.add_argument("--previous-sha256")
    parser.add_argument("--genesis",action="store_true")
    parser.add_argument("--events",required=True)
    parser.add_argument("--main-sha",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    result=resume(args.previous,args.previous_sha256,args.events,args.main_sha,genesis=args.genesis)
    dest=Path(args.output)
    if dest.exists():
        raise ValueError("OUTPUT_EXISTS_FAIL_CLOSED")
    dest.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(result,sort_keys=True,separators=(",",":"),ensure_ascii=True)+"\n").encode()
    with dest.open("xb") as f:
        f.write(data)
    print(json.dumps({"output":str(dest),"bytes_sha256":hashlib.sha256(data).hexdigest(),"chain_sha256":result["chain_sha256"],"events":len(result["events"]),"training_authority":False},sort_keys=True))

if __name__=="__main__":
    main()
