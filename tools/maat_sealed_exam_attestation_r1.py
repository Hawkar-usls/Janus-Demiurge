"""MAAT independent sealed-exam provenance attestation. Read-only and fail-closed.

A manifest is evidence only when its source bytes, external custody and freeze
precedence can be independently verified. This tool never grants training rights.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tools.g66_sealed_exam_manifest_builder import build

def sha(data):
    return hashlib.sha256(data).hexdigest()

def attest(index_path, exam_dir, custody_path):
    source = build()
    index_bytes = Path(index_path).read_bytes()
    exam = json.loads(index_bytes)
    custody = json.loads(Path(custody_path).read_bytes())
    issues = []
    if exam.get("schema") != "janus.maat.sealed_exam.index.r1":
        issues.append("EXAM_SCHEMA")
    if not exam.get("exam_version") or not isinstance(exam.get("materials"), list) or not exam["materials"]:
        issues.append("MISSING_EXAM_MATERIALS")
    if custody.get("index_sha256") != sha(index_bytes):
        issues.append("CUSTODY_INDEX_HASH")
    if not custody.get("external_attestor") or not custody.get("freeze_commit_sha") or not custody.get("freeze_run_id"):
        issues.append("MISSING_INDEPENDENT_CUSTODY")
    # A field inside the downloaded artifact is not independent evidence.
    # GitHub run/artifact identity must be checked outside this untrusted JSON.
    issues.append("CUSTODY_GITHUB_RUN_NOT_INDEPENDENTLY_VERIFIED")
    freeze = custody.get("freeze_at_utc")
    if not isinstance(freeze, str) or not freeze.endswith("Z"):
        issues.append("MISSING_FREEZE_TIME")
    source_ids = set()
    source_derivatives = set()
    first_created = None
    for item in source["sources"]:
        source_ids.add(item["root"])
        if item["created_at"]:
            first_created = min(first_created, item["created_at"]) if first_created else item["created_at"]
        for task in item["tasks"]:
            source_ids.add(task["task_id"])
            source_derivatives.add(task["exact_derivative_sha256"])
    if isinstance(freeze, str) and freeze.endswith("Z") and first_created and freeze > first_created:
        issues.append("FREEZE_AFTER_SOURCE_CREATION")
    exam_ids = set()
    exam_derivatives = set()
    materials = exam.get("materials")
    for material in materials if isinstance(materials, list) else []:
        if not isinstance(material, dict):
            issues.append("MALFORMED_MATERIAL")
            continue
        rel = material.get("path", "")
        if not isinstance(rel, str):
            issues.append("MISSING_OR_UNSAFE_MATERIAL")
            continue
        path = Path(exam_dir) / rel
        if (not rel or Path(rel).is_absolute() or ".." in Path(rel).parts
                or not path.is_file() or not path.resolve().is_relative_to(Path(exam_dir).resolve())):
            issues.append("MISSING_OR_UNSAFE_MATERIAL")
            continue
        if sha(path.read_bytes()) != material.get("sha256"):
            issues.append("MATERIAL_SHA_MISMATCH")
        if not material.get("source_id") or not isinstance(material.get("derivation_chain"), list):
            issues.append("INCOMPLETE_MATERIAL_LINEAGE")
        exam_ids.add(material.get("source_id"))
        if isinstance(material.get("derivation_chain"), list):
            exam_derivatives.update(x for x in material["derivation_chain"] if isinstance(x, str))
        exam_derivatives.add(material.get("sha256"))
    if source_ids & exam_ids:
        issues.append("EXACT_SOURCE_OVERLAP")
    if source_derivatives & exam_derivatives:
        issues.append("KNOWN_DERIVATIVE_OVERLAP")
    # A signed, independently checked semantic review is required; a self-asserted
    # Boolean in the exam index must not silently become an admission PASS.
    issues.append("SEMANTIC_INDEPENDENCE_NOT_EXTERNALLY_ATTESTED")
    issues.append("PROSPECTIVE_FREEZE_PRECEDENCE_NOT_INDEPENDENTLY_VERIFIED")
    return {
        "schema": "janus.maat.sealed_exam.attestation.r1",
        "exam_index_sha256": sha(index_bytes),
        "source_receipt_sha256": source["source_receipt_sha256"],
        "issues": sorted(set(issues)),
        "status": "FAIL" if any(x in issues for x in (
            "EXACT_SOURCE_OVERLAP", "KNOWN_DERIVATIVE_OVERLAP",
            "MATERIAL_SHA_MISMATCH", "FREEZE_AFTER_SOURCE_CREATION")) else "HOLD",
        "training_authority": False, "promotion_authority": False,
        "gradient_updates": 0,
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--exam-dir", type=Path, required=True)
    p.add_argument("--custody", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a=p.parse_args()
    result=attest(a.index,a.exam_dir,a.custody)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(result["status"],result["issues"])

if __name__=="__main__":
    main()
