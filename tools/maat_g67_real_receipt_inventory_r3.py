"""Build an evidence inventory from JANUS's verified, committed GitHub receipts.

This is NOT a training/validation membership ledger or a frozen MAAT panel.
Do not infer role membership from an observation's mere presence in the archive.
"""
import json
import os
from collections import Counter
from pathlib import Path
from janus_model.extensions import generation67_proof as proof
from janus_model.extensions import g67_prospective_panels as panels

OUT=Path("runtime/g67-maat-source-inventory-r3")
def inventory(records):
    by_root={}
    for row in records:
        root=row["root"]
        if root not in by_root:
            by_root[root]={"repository":row["repository"],"workflow":row["workflow"],
                           "run":row["run"],"attempt":row["attempt"],"head":row["head"],
                           "root":root,"created_at":row["created_at"],
                           "source_receipt_sha256":row["source_receipt_sha256"],"tasks":[]}
        by_root[root]["tasks"].append({"task":row["task"],"feature_sha256":row["feature_sha256"],
                                       "target":row["target"]})
    groups=sorted(by_root.values(),key=lambda x:(x["created_at"],x["root"]))
    for group in groups:
        group["tasks"].sort(key=lambda x:x["task"])
    return groups

def main():
    if any(os.environ.get(k)!=v for k,v in (
        ("GITHUB_ACTIONS","true"),("GITHUB_REPOSITORY","Hawkar-usls/Janus-Demiurge"),
        ("GITHUB_REF","refs/heads/main"))):
        raise RuntimeError("MAIN_ACTIONS_ONLY")
    contract=proof.load_protocol()
    rows=panels.verified_observations(contract)
    groups=inventory(rows)
    report={"schema":"janus.maat.g67.real_receipt_inventory.r3",
            "source":"committed LIVE_EXPERIENCE_INTAKE_R1 candidate receipts via verified_observations",
            "protocol_git_blob":proof.PROTOCOL_BLOB,
            "verified_task_rows":len(rows),"verified_source_groups":len(groups),
            "outcomes":dict(Counter(row["target"] for row in rows)),
            "source_groups":groups,
            "training_membership_proven":False,"validation_membership_proven":False,
            "spent_exam_membership_proven":False,"independent_exam_source_proven":False,
            "external_source_disjointness_proven":False,
            "frozen_before_scoring":False,"frozen_panel":None,
            "no_candidate_scoring":True,"exam_admitted":False,"production_authority":False,
            "maat_status":"HOLD",
            "missing_evidence":["EXACT_TRAINING_MEMBERSHIP_RECEIPTS",
                                "EXACT_VALIDATION_MEMBERSHIP_RECEIPTS",
                                "SPENT_EXAM_MEMBERSHIP_RECEIPTS",
                                "INDEPENDENT_FUTURE_EXAM_SOURCE_RECEIPTS",
                                "PRE_SCORING_FROZEN_PANEL_ATTESTATION",
                                "EXTERNAL_SOURCE_CONTENT_AND_SEMANTIC_DISJOINTNESS"]}
    report["sha256"]=proof.sha(report)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"inventory.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("G67_SOURCE_INVENTORY_SUMMARY="+json.dumps({k:v for k,v in report.items() if k!="source_groups"},sort_keys=True))
if __name__=="__main__":
    main()
