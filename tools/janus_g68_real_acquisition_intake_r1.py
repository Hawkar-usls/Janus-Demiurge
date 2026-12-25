"""Read-only acquisition source intake for G68; no scoring without verified exclusions."""
import json,os
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from janus_model.extensions import generation67_proof as proof,g67_prospective_panels as panels,native_portable as portable
CANDIDATES={"G68-A":"02fac827d51efabaa5849ed14e37ab67ba982cf3ff8af1588feb70e6d0f5b685",
"G68-B":"f3cdc01f10ee1b4de514b0200540c5247bf6e5e4790338e6f2ce65312cb1b3d3"}
def main():
    if os.getenv("GITHUB_ACTIONS")!="true" or os.getenv("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge":
        raise RuntimeError("ACTIONS_ONLY")
    root=Path("runtime/g68-acquisition")
    source=json.loads((root/"producer-runs.json").read_text())
    contract=proof.load_protocol()
    observations=panels.verified_observations(contract)
    output={}
    for label,sha in CANDIDATES.items():
        run=source[label]
        if run["conclusion"]!="success" or run["status"]!="completed" or run["head_repository"]["full_name"]!="Hawkar-usls/Janus-Demiurge":
            raise RuntimeError("INVALID_PRODUCER_RUN_"+label)
        cutoff=panels.utc(run["updated_at"])
        future=[r for r in observations if panels.utc(r["created_at"])>cutoff]
        counts=Counter(r["target"] for r in future)
        output[label]={"candidate_sha256":sha,"producer_run":run["id"],
          "cutoff_utc":cutoff.isoformat(),"post_candidate_rows":len(future),
          "success":counts["success"],"failure":counts["failure"],
          "workflow_families":len({(r["repository"],r["workflow"]) for r in future}),
          "source_receipt_sha256s":sorted({r["source_receipt_sha256"] for r in future}),
          "source_roots":sorted({r["root"] for r in future}),
          "source_exclusion_verified":False,"frozen_panel":False,
          "acquisition_exam":"HOLD"}
    receipt=portable.seal({"schema":"janus.maat.g68.real_acquisition_intake.r1",
      "source_kind":"COMMITTED_CONDUCTOR_INTAKE_RECEIPTS","observations_read":len(observations),
      "candidates":output,"independent_exam":False,"promotion_authority":False,
      "reason":"TRAIN_VALIDATION_SPENT_EXCLUSION_AND_FROZEN_UNSEEN_PANEL_NOT_PROVEN"})
    root.mkdir(parents=True,exist_ok=True)
    (root/"real-source-intake.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print("G68_REAL_ACQUISITION_INTAKE="+json.dumps(receipt,sort_keys=True))
if __name__=="__main__":main()
