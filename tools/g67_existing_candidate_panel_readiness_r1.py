"""Read-only G67 panel inventory for the exact G66 one-step candidate.

This inventories source-bound observations; it does not select or score exams.
"""
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from janus_model.extensions import generation67_proof as proof
from janus_model.extensions import g67_prospective_panels as panels

ROOT=Path("runtime/g66-survive-handoff")
def need(ok, reason):
    if not ok: raise ValueError(reason)

def main():
    source=json.loads((ROOT/"source-run.json").read_text())
    candidate=json.loads((ROOT/"survive-anchor.json").read_text())
    contract=proof.load_protocol()
    need(source["id"]==int(candidate["source_run"]) and source["head_sha"]==candidate["source_head"],"SOURCE_IDENTITY")
    need(source["conclusion"]=="success" and source["run_attempt"]==1,"SOURCE_NOT_IMMUTABLE")
    need(candidate["exact_custody"]=="PASS" and candidate["production_authority"] is False,"CANDIDATE_CUSTODY")
    cutoff=panels.utc(source["updated_at"])
    records=panels.verified_observations(contract)
    future=[row for row in records if panels.utc(row["created_at"])>cutoff]
    latest=max((panels.utc(row["created_at"]) for row in records),default=None)
    earlier=[row for row in records if panels.utc(row["created_at"])<=cutoff]
    roots_after={row["root"] for row in future}
    latest_before=max((panels.utc(row["created_at"]) for row in earlier),default=None)
    classes=Counter(row["target"] for row in future)
    families={(row["repository"],row["workflow"]) for row in future}
    result={
      "schema":"janus.g67.existing_candidate.panel_readiness.r1",
      "source_run":source["id"],
      "source_head":source["head_sha"],
      "candidate_manifest_sha256":candidate["candidate_manifest_sha256"],
      "candidate_weights_sha256":candidate["candidate_weights_sha256"],
      "candidate_publication_cutoff_utc":cutoff.isoformat(),
      "verified_observation_rows":len(records),
      "latest_verified_source_utc":latest.isoformat() if latest else None,
      "latest_before_candidate_utc":latest_before.isoformat() if latest_before else None,
      "post_candidate_distinct_source_roots":len(roots_after),
      "freshness_gap_seconds":int((cutoff-latest).total_seconds()) if latest else None,
      "freshness_diagnosis":"NO_COMMITTED_POST_CANDIDATE_RECEIPTS" if not future else "POST_CANDIDATE_RECEIPTS_PRESENT",
      "scope_warning":"COMMITTED_INTAKE_ONLY__DOES_NOT_PROVE_ABSENCE_OF_LIVE_ACTIONS",
      "post_candidate_rows":len(future),
      "post_candidate_success":classes["success"],
      "post_candidate_failure":classes["failure"],
      "post_candidate_workflow_families":len(families),
      "training_validation_spent_disjointness":"NOT_PROVEN",
      "protected_skill_panel":"NOT_AVAILABLE",
      "acquisition":"HOLD",
      "retention":"HOLD",
      "application":"HOLD",
      "heredity":"HOLD",
      "autonomy":"HOLD",
      "full_survive":"HOLD",
      "g67":"HOLD",
      "production_authority":False,
      "reason":"RAW_PANEL_PROVENANCE_EXCLUSIONS_AND_PROTECTED_SKILL_REPLAY_NOT_PROVEN",
    }
    result["sha256"]=proof.sha(result)
    out=ROOT/"panel-readiness.json"
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\\n")
    print("G67_PANEL_READINESS="+json.dumps(result,sort_keys=True))
if __name__=="__main__": main()
