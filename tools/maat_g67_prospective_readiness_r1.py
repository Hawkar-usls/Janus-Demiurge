"""Independent G67 acquisition/application evidence inventory; no scoring or promotion."""
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from janus_model.extensions import generation67_proof as proof
from janus_model.extensions import g67_prospective_panels as panels

OUT=Path("runtime/g67-maat-prospective")
def main():
    assert os.environ.get("GITHUB_ACTIONS")=="true"
    assert os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
    assert os.environ.get("GITHUB_REF")=="refs/heads/main"
    run=json.loads((OUT/"source-run.json").read_text())
    assert run["id"]==51458053365 and run["conclusion"]=="success" and run["status"]=="completed"
    assert run["head_repository"]["full_name"]=="Hawkar-usls/Janus-Demiurge"
    cutoff=datetime.fromisoformat(run["updated_at"].replace("Z","+00:00"))
    contract=proof.load_protocol()
    records=panels.verified_observations(contract)
    future=[r for r in records if panels.utc(r["created_at"])>cutoff]
    by_class=Counter(r["target"] for r in future)
    families={(r["repository"],r["workflow"]) for r in future}
    # A source inventory cannot assert disjointness from training/validation or prior exams.
    report={
      "schema":"janus.maat.g67.prospective_source_readiness.r1",
      "producer_run":run["id"],
      "candidate_sha256":"f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba",
      "candidate_publication_cutoff_utc":cutoff.isoformat(),
      "verified_receipt_rows":len(records),
      "post_candidate_rows":len(future),
      "post_candidate_success":by_class["success"],
      "post_candidate_failure":by_class["failure"],
      "post_candidate_workflow_families":len(families),
      "acquisition":{"status":"HOLD","required_groups":6,"required_success":3,"required_failure":3,
        "reason":"TRAIN_VALIDATION_AND_SPENT_EXCLUSION_AND_FROZEN_PANEL_NOT_PROVEN"},
      "application":{"status":"HOLD","required_groups":6,"required_success":3,"required_failure":3,
        "reason":"DISJOINT_NEW_WORKFLOW_FAMILIES_AND_FROZEN_PANEL_NOT_PROVEN"},
      "retention":{"status":"HOLD","reason":"PROTECTED_SKILL_REPLAY_NOT_YET_IMPLEMENTED"},
      "no_candidate_scoring":True,"production_authority":False,"gs_delta":0}
    report["sha256"]=proof.sha(report)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"readiness.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("G67_MAAT_PROSPECTIVE_READINESS="+json.dumps(report,sort_keys=True))
if __name__=="__main__":
    main()
