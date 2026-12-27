"""Read-only acquisition source intake for G68; no scoring without verified exclusions."""
import json,os
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from janus_model.extensions import generation67_proof as proof,g67_prospective_panels as panels,native_portable as portable
CANDIDATES={"G68-NEW":"955f45f84e4ed7c1b98ce8fb1ca8d2d5eeac19fae5d7adf6539f215ea809bd5a"}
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
    # Primary GitHub run/artifact metadata are observations, never exam labels or source bytes.
    primary=[]
    for run_id in (52142787399,52144658066):
        meta=json.loads((root/f'run-{run_id}.json').read_text())
        arts=json.loads((root/f'artifacts-{run_id}.json').read_text())
        if meta['id']!=run_id or meta['head_repository']['full_name']!='Hawkar-usls/Janus-Demiurge' or meta['run_attempt']!=1:
            raise RuntimeError('PRIMARY_SOURCE_IDENTITY_MISMATCH')
        primary.append({'run':run_id,'head_sha':meta['head_sha'],'created_at':meta['created_at'],
          'conclusion':meta['conclusion'],'artifact_metadata':[
            {'id':a['id'],'name':a['name'],'size_in_bytes':a['size_in_bytes'],'expired':a['expired']}
            for a in arts['artifacts']], 'source_bytes_sha256_verified':False,
          'training_validation_spent_exclusion_verified':False,'admission':'QUARANTINE'})
    custody=json.loads((root/'tachyon-byte-custody.json').read_text())
    if {a['artifact_id'] for a in custody['sources']}!={17990530905,17990520834,17990341545}:
        raise RuntimeError('TACHYON_ARTIFACT_CUSTODY_MISSING')
    receipt=portable.seal({'tachyon_primary_byte_custody':custody,'postcutoff_primary_metadata_quarantine':primary,"schema":"janus.maat.g68.real_acquisition_intake.r1",
      "source_kind":"COMMITTED_CONDUCTOR_INTAKE_RECEIPTS","observations_read":len(observations),
      "candidates":output,"independent_exam":False,"promotion_authority":False,
      "reason":"TRAIN_VALIDATION_SPENT_EXCLUSION_AND_FROZEN_UNSEEN_PANEL_NOT_PROVEN"})
    root.mkdir(parents=True,exist_ok=True)
    (root/"real-source-intake.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print("G68_REAL_ACQUISITION_INTAKE="+json.dumps(receipt,sort_keys=True))
if __name__=="__main__":main()
