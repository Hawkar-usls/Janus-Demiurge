"""Fail-closed validator for the ARCUS R1.1 traceability snapshot."""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

EXPECTED = {"arcs": 12, "mechanics": 32, "formulas": 67, "hypotheses": 13}
VALID_IMPL = {"IMPLEMENTED", "PARTIAL", "SPEC_ONLY", "NOT_FOUND", "NOT_APPLICABLE"}
VALID_VER = {"PASS", "HOLD", "FAIL", "NOT_TESTED"}
SHA = re.compile(r"^[0-9a-f]{40}$")

def validate(data):
    errors = []
    ids = []
    for section, count in EXPECTED.items():
        rows = data.get(section)
        if not isinstance(rows, list) or len(rows) != count:
            errors.append(f"{section}: expected {count} rows")
            continue
        ids.extend(row.get("id") for row in rows)
        for row in rows:
            if row.get("implementation_status") not in VALID_IMPL:
                errors.append(f"{row.get('id')}: invalid implementation_status")
            if row.get("verification_status") not in VALID_VER:
                errors.append(f"{row.get('id')}: invalid verification_status")
            if row.get("scope") not in {"MATH_ONLY", "BEHAVIOR_ONLY", "MATH_AND_BEHAVIOR"}:
                errors.append(f"{row.get('id')}: invalid scope")
            behavior_pass = row.get("verification_status") == "PASS" and row.get("scope") != "MATH_ONLY"
            if behavior_pass and not (
                row.get("implementation_status") == "IMPLEMENTED"
                and row.get("independent_maat") is True
            ):
                errors.append(f"{row.get('id')}: behavioral PASS without IMPLEMENTED + independent MAAT")
            if row.get("implementation_status") == "IMPLEMENTED":
                required = ("code_path", "code_snapshot_commit_sha", "file_blob_sha", "test_path", "result_ids")
                for key in required:
                    if not row.get(key):
                        errors.append(f"{row.get('id')}: IMPLEMENTED missing {key}")
                if row.get("verification_status") != "PASS" or row.get("independent_maat") is not True:
                    errors.append(f"{row.get('id')}: IMPLEMENTED requires PASS and independent_maat=true")
                if row.get("scope") == "MATH_ONLY":
                    errors.append(f"{row.get('id')}: MATH_ONLY cannot establish implementation")
            if row.get("source_refs"):
                if row.get("source_resolution_status") != "DANGLING_IN_ATLAS":
                    errors.append(f"{row.get('id')}: unresolved source refs not disclosed")
    if len(ids) != 124 or len(set(ids)) != 124:
        errors.append("record IDs must be 124 unique values")
    by_id = set(ids)
    for row in data.get("arcs", []) + data.get("mechanics", []):
        for ref in row.get("formula_refs", []):
            if ref not in by_id:
                errors.append(f"{row.get('id')}: dangling formula ref {ref}")
    for row in data.get("hypotheses", []):
        for ref in row.get("mechanics_refs", []):
            if ref not in by_id:
                errors.append(f"{row.get('id')}: dangling mechanics ref {ref}")
    summary = data.get("summary", {})
    expected_impl = {"IMPLEMENTED":0,"PARTIAL":8,"SPEC_ONLY":83,"NOT_FOUND":20,"NOT_APPLICABLE":13}
    observed_impl = {k:sum(r.get("implementation_status")==k for s in EXPECTED for r in data.get(s,[])) for k in expected_impl}
    if observed_impl != expected_impl:
        errors.append(f"implementation summary mismatch: {observed_impl}")
    observed_ver = {
        "PASS_MATH_ONLY":sum(r.get("verification_status")=="PASS" and r.get("scope")=="MATH_ONLY" for s in EXPECTED for r in data.get(s,[])),
        "HOLD":sum(r.get("verification_status")=="HOLD" for s in EXPECTED for r in data.get(s,[])),
        "NOT_TESTED":sum(r.get("verification_status")=="NOT_TESTED" for s in EXPECTED for r in data.get(s,[])),
        "FAIL":sum(r.get("verification_status")=="FAIL" for s in EXPECTED for r in data.get(s,[]))
    }
    if observed_ver != {"PASS_MATH_ONLY":56,"HOLD":2,"NOT_TESTED":66,"FAIL":0}:
        errors.append(f"verification summary mismatch: {observed_ver}")
    if len(data.get("source_resolution",{}).get("dangling_refs",[])) != 32:
        errors.append("expected exactly 32 unique dangling SRC refs")
    return errors, {"records":len(ids),"implementation":observed_impl,"verification":observed_ver,
                    "dangling_src_refs":len(data.get("source_resolution",{}).get("dangling_refs",[]))}

def main():
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path("data/ARCUS_TRACEABILITY_R1_1.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    errors, summary = validate(data)
    print(json.dumps({"status":"FAIL" if errors else "PASS","summary":summary,"errors":errors},indent=2))
    raise SystemExit(1 if errors else 0)

if __name__ == "__main__":
    main()
