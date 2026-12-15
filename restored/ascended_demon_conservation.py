"""ASCENDED DEMON R1A: reversible conservation, never a training claim."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import time
import zlib
from pathlib import Path
from restored.maxwell_compactor import compact_file

PIN = "c9acbd2dc4d5cdf6e576fe05a968cfa64b6db78f"
MAX_BYTES = 16 * 1024 * 1024

def sha(data):
    return hashlib.sha256(data).hexdigest()

def exclusive(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())

def restore(packed, expected_sha, expected_size):
    decoder = zlib.decompressobj()
    data = decoder.decompress(packed, expected_size + 1)
    if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("invalid or incomplete stream")
    if len(data) != expected_size or sha(data) != expected_sha:
        raise ValueError("original byte integrity mismatch")
    return data

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    root = a.source.resolve()
    out = a.output.resolve()
    if out == root or root in out.parents:
        raise ValueError("output must be outside source")
    actual_pin = subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"], text=True).strip()
    if actual_pin != PIN:
        raise ValueError("unapproved source pin")
    names = subprocess.check_output(["git","-C",str(root),"ls-files","-z","--","data/beetle-inbox","data/beetle-runtime"]).split(b"\0")
    candidates = []
    for name in names:
        if not name:
            continue
        rel = os.fsdecode(name)
        p = root / rel
        if p.is_symlink() or not p.is_file() or root not in p.resolve().parents:
            continue
        if p.suffix.lower() not in {".json",".jsonl",".txt",".md"}:
            continue
        size = p.stat().st_size
        if 0 < size <= 1024*1024:
            candidates.append((rel,p,size))
    if len(candidates) < 8:
        raise ValueError("insufficient real source files")
    candidates.sort(key=lambda r:r[0])
    # Spread selection across the actual tracked corpus; no fabricated documents.
    n = min(32,len(candidates))
    selected = [candidates[i*(len(candidates)-1)//(n-1)] for i in range(n)]
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    total = 0
    for rel,p,size in selected:
        if total+size > MAX_BYTES:
            continue
        data = p.read_bytes()
        original_sha = sha(data)
        # Original historical implementation is called directly, without modification.
        start = time.process_time_ns()
        crystal = compact_file(p)
        legacy_ns = time.process_time_ns()-start
        start = time.process_time_ns()
        packed = zlib.compress(data, level=6)
        pack_ns = time.process_time_ns()-start
        name = original_sha+".zlib"
        dest = out/name
        if dest.exists():
            if dest.read_bytes() != packed:
                raise ValueError("content-address collision")
        else:
            exclusive(dest,packed)
        start = time.process_time_ns()
        recovered = restore(dest.read_bytes(),original_sha,len(data))
        restore_ns = time.process_time_ns()-start
        if recovered != data or p.read_bytes() != data:
            raise ValueError("source or roundtrip modified")
        # Reject corrupted archive with unchanged expected provenance.
        corrupted = bytearray(packed)
        corrupted[len(corrupted)//2] ^= 1
        try:
            restore(bytes(corrupted),original_sha,len(data))
        except (ValueError,zlib.error):
            corruption_rejected = True
        else:
            raise ValueError("corrupted archive accepted")
        rows.append({"source":rel,"source_sha256":original_sha,"source_bytes":len(data),
                     "packed_file":name,"packed_sha256":sha(packed),"packed_bytes":len(packed),
                     "exact_roundtrip":True,"source_unchanged":True,"corruption_rejected":corruption_rejected,
                     "legacy_crystal":crystal,"legacy_cpu_ns":legacy_ns,"pack_cpu_ns":pack_ns,"restore_cpu_ns":restore_ns})
        total += len(data)
    if len(rows)<8:
        raise ValueError("insufficient measured files")
    for row in rows:
        if sha((root/row["source"]).read_bytes()) != row["source_sha256"]:
            raise ValueError("source changed after exam")
    report = {"schema":"janus.ascended_demon.r1a.v1","source_pin":PIN,"run_id":os.getenv("GITHUB_RUN_ID"),
              "original_maxwell":"restored/maxwell_compactor.py","files":len(rows),
              "original_bytes":total,"compressed_payload_bytes":sum(r["packed_bytes"] for r in rows),
              "exact_roundtrips":sum(r["exact_roundtrip"] for r in rows),"corruption_rejections":sum(r["corruption_rejected"] for r in rows),
              "source_unchanged":True,"source_delete_operations":0,
              "timing_comparison_equivalent":False,"compute_reduction_proven":False,
              "semantic_utility_proven":False,"neural_training":False,"retention_exam":False,
              "independent_ego_snap":False,"production_promotion":False,"GS_delta_awarded":0,
              "conservation_status":"PASS_MEASURED_CORPUS","overall_status":"HOLD_R1B_NEURAL_AND_INDEPENDENT_EXAM","records":rows}
    exclusive(out/"result.json",(json.dumps(report,indent=2,ensure_ascii=False)+"\n").encode())
    print(json.dumps({k:v for k,v in report.items() if k!="records"},ensure_ascii=False))
if __name__=="__main__":
    main()
