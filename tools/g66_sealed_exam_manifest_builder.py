"""Read-only source lineage inventory for future independent sealed-exam attestation.

Never creates an exam, certifies independence, or authorizes training.
"""
import argparse
import hashlib
import json
from pathlib import Path

from tools.g66_eight_source_readonly_validator import ROOT, RECEIPT, digest


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(receipt=RECEIPT, root=ROOT):
    receipt = Path(receipt)
    records = json.loads(receipt.read_text())["source_records"]
    sources = []
    for record in records:
        path = Path(root) / "candidates" / (record["root"] + ".json")
        data = json.loads(path.read_text())
        if data["root"] != record["root"] or data["identity"]["run"] != record["run"]:
            raise ValueError("SOURCE_BINDING_MISMATCH")
        tasks = []
        for task in data.get("tasks", []):
            tasks.append({
                "task_id": task["task_id"],
                "exact_derivative_sha256": digest({"input": task.get("input"),
                                                   "target_kind": task.get("target_kind")}),
            })
        sources.append({
            "root": record["root"], "file_sha256": sha256(path),
            "repository": data["identity"]["repository"],
            "head": data["identity"]["head"],
            "workflow": data["identity"]["workflow"],
            "run": data["identity"]["run"],
            "attempt": data["identity"]["attempt"],
            "created_at": data.get("run_metadata", {}).get("created_at"),
            "tasks": tasks,
        })
    return {
        "schema": "janus.g66.sealed_exam.source_lineage_inventory.r1",
        "source_receipt_sha256": sha256(receipt),
        "sources": sources,
        "sealed_exam": {
            "independent_exam_manifest": None,
            "external_attestor": None,
            "exam_artifact_sha256": None,
            "freeze_at_utc": None,
            "source_and_derivative_overlap": "UNVERIFIED",
            "semantic_overlap": "UNVERIFIED",
            "status": "HOLD_INDEPENDENT_EXAM_PROVENANCE_REQUIRED",
        },
        "status": "METHOD_ADMISSION_HOLD",
        "training_authority": False,
        "promotion_authority": False,
        "gradient_updates": 0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("PROTECTED_SOURCE_DIRECTORY")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(build(), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
