"""Read-only bridge: real R8 lineage vs prospective G67 panel contract.

No exam construction, scores, gradients, semantic PASS, or admission authority.
"""
import argparse
import json
from pathlib import Path
from tools.g66_sealed_exam_manifest_builder import build
from janus_model.extensions import g67_prospective_panels as panels

def audit():
    source=build()
    roots=set()
    tasks=set()
    features=set()
    duplicates=[]
    for record in source["sources"]:
        if record["root"] in roots: duplicates.append("DUPLICATE_ROOT")
        roots.add(record["root"])
        for task in record["tasks"]:
            if task["task_id"] in tasks: duplicates.append("DUPLICATE_TASK")
            tasks.add(task["task_id"])
            if task["exact_derivative_sha256"] in features: duplicates.append("DUPLICATE_EXACT_DERIVATIVE")
            features.add(task["exact_derivative_sha256"])
    return {
        "schema":"janus.maat.g67.r8_prospective_bridge.r1",
        "source_receipt_sha256":source["source_receipt_sha256"],
        "r8_source_count":len(source["sources"]),
        "r8_task_count":len(tasks),
        "r8_exact_derivative_count":len(features),
        "prospective_contract_schema":panels.SCHEMA,
        "prospective_freeze_before_scoring_required":True,
        "prospective_new_after_candidate_publication_required":True,
        "independent_source_receipt_verification":"REQUIRED",
        "github_custody_receipt":"REQUIRED",
        "prospective_exam_index":"NOT_PROVIDED",
        "semantic_paraphrase_overlap":"UNVERIFIED_REQUIRES_INDEPENDENT_REVIEW",
        "issues":sorted(set(duplicates+["NO_VERIFIED_INDEPENDENT_EXAM_CORPUS","NO_SEMANTIC_PARAPHRASE_ATTESTATION"])),
        "status":"FAIL" if duplicates else "HOLD",
        "training_authority":False,"promotion_authority":False,"gradient_updates":0,
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    report=audit()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\\n")
    print(report["status"],report["issues"])

if __name__=="__main__":main()
