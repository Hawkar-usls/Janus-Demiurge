"""Fail-closed MAAT source isolation and frozen panel admission; no model scoring."""
import hashlib
import json
import os
from pathlib import Path

ROLES=("training","validation","spent_exam","acquisition","application","retention","heredity","autonomy")
REQUIRED=("source_id","source_version","content_sha256","semantic_group_sha256","family","captured_at_utc")
OUT=Path("runtime/g67-maat-isolation-r2/receipt.json")
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
def check(manifest):
    errors=[]
    if not isinstance(manifest,dict) or manifest.get("schema")!="janus.maat.g67.isolation_manifest.r2":
        return ["INVALID_MANIFEST_SCHEMA"]
    if manifest.get("candidate_sha256") is None or not isinstance(manifest.get("candidate_sha256"),str) or len(manifest["candidate_sha256"])!=64:
        errors.append("CANDIDATE_BINDING_MISSING")
    if manifest.get("frozen_before_scoring") is not True:
        errors.append("FREEZE_BEFORE_SCORING_NOT_PROVEN")
    partitions=manifest.get("partitions")
    if not isinstance(partitions,dict):
        return errors+["PARTITIONS_MISSING"]
    if set(partitions)!=set(ROLES):
        errors.append("PARTITIONS_INCOMPLETE")
    seen={}
    for role in ROLES:
        rows=partitions.get(role)
        if not isinstance(rows,list) or not rows:
            errors.append("MISSING_PROVENANCE_"+role.upper())
            continue
        for index,row in enumerate(rows):
            if not isinstance(row,dict) or any(not isinstance(row.get(k),str) or not row[k] for k in REQUIRED):
                errors.append("INVALID_SOURCE_ROW_"+role.upper()+"_"+str(index))
                continue
            if len(row["content_sha256"])!=64 or len(row["semantic_group_sha256"])!=64:
                errors.append("INVALID_HASH_"+role.upper()+"_"+str(index))
                continue
            # Exact source, version, bytes and semantic family must not cross roles.
            for key in (("id",row["source_id"]),("version",row["source_id"],row["source_version"]),
                        ("bytes",row["content_sha256"]),("semantic",row["semantic_group_sha256"])):
                if key in seen and seen[key]!=role:
                    errors.append("CROSS_PARTITION_OVERLAP_"+key[0].upper())
                seen.setdefault(key,role)
    return sorted(set(errors))
def main():
    if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main":
        raise RuntimeError("MAIN_ACTIONS_ONLY")
    path=Path("runtime/g67-maat-isolation-r2/input-manifest.json")
    manifest=json.loads(path.read_text()) if path.is_file() else None
    errors=check(manifest)
    receipt={"schema":"janus.maat.g67.isolation_receipt.r2","manifest_present":manifest is not None,
             "manifest_sha256":digest(manifest) if manifest is not None else None,
             "isolation_proven":not errors,"errors":errors,"exam_admitted":False,
             "candidate_scored":False,"production_authority":False,
             "maat_status":"HOLD","reason":"INDEPENDENT_EXAM_EXECUTION_NOT_PROVEN" if not errors else "SOURCE_ISOLATION_NOT_PROVEN"}
    receipt["sha256"]=digest(receipt)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print("G67_MAAT_ISOLATION="+json.dumps(receipt,sort_keys=True))
    # Missing evidence is an explicit HOLD receipt, not a green proof.
    # HOLD is a valid audited result; never convert it into exam PASS.
if __name__=="__main__":
    main()
