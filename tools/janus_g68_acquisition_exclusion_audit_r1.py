"""Fail-closed real source exclusion audit; never freeze an undersized exam panel."""
import json,os
from collections import Counter
from pathlib import Path
from tools import conductor_live_experience_intake_r1 as intake
from tools import conductor_live_experience_train_r1 as trainer
from tools.beacon_external_receiver import seal,check,sha
from janus_model.extensions import g67_prospective_panels as panel,generation67_proof as proof
def main():
    if os.getenv("GITHUB_ACTIONS")!="true":raise RuntimeError("ACTIONS_ONLY")
    source=Path("runtime/g68-acquisition/conductor-source-custody.json")
    data=json.loads(source.read_text());check(data)
    contract=proof.load_protocol()
    training_path=trainer.ROOT/"plan.json"
    training=trainer.read(training_path)
    training_roots={g["root"] for g in training["groups"]}
    known=panel.verified_observations(contract)
    known_keys={v for r in known for v in panel.keys(r)}
    seen=set();rows=[];blocked=[]
    for entry in data["rows"]:
        if entry["status"]!="SOURCE_REVERIFIED_PENDING_EXCLUSION":continue
        obj=entry["source"];intake.validate_candidate(obj,entry["root"])
        if obj["sha256"]!=entry["receipt_sha256"]:raise ValueError("RECEIPT_MISMATCH")
        ident=obj["identity"];k=(ident["repository"],ident["head"])
        if k in seen:
            blocked.append({"run":entry["run"],"reason":"REPEATED_HEAD_GROUP"});continue
        seen.add(k)
        if entry["root"] in training_roots:
            blocked.append({"run":entry["run"],"reason":"TRAINING_ROOT"});continue
        source_rows=[]
        for task in obj["tasks"]:
            q=task["input"];ids=trainer.feature(ident["workflow"],q["job"],q["step"],contract["baseline"]["configuration"]["context_length"])
            if ids is None:continue
            r={**ident,"root":obj["root"],"task":task["task_id"],"feature_sha256":sha(ids),
               "target":task["observed_target"],"created_at":obj["run_metadata"]["created_at"],
               "source_receipt_sha256":obj["sha256"]}
            panel.validate(r,ident["repository"])
            if set(panel.keys(r))&known_keys:
                blocked.append({"run":entry["run"],"reason":"COMMITTED_INTAKE_ROOT_TASK_FEATURE_OR_HEAD_OVERLAP"})
                source_rows=[];break
            source_rows.append(r)
        rows.extend(source_rows)
    # No inference from unexamined validation or spent panels. All exclusions remain required.
    families={ (r["repository"],r["workflow"]) for r in rows}
    roots={r["root"] for r in rows}
    classes=Counter(r["target"] for r in rows)
    quotas=contract["prospective_data"]["acquisition"]
    eligible= len(roots)>=quotas["groups"] and len(families)>=quotas["minimum_workflow_families"] and all(classes[c]>=quotas[c] for c in ("success","failure"))
    receipt=seal({"schema":"janus.g68.acquisition.exclusion_audit.r1",
       "source_receipt_sha256":data["sha256"],"training_plan_sha256":training["sha256"],
       "committed_intake_rows":len(known),"candidate_rows_after_known_exclusions":len(rows),
       "candidate_roots":len(roots),"candidate_workflow_families":len(families),
       "candidate_step_labels":dict(classes),"blocked":blocked,
       "frozen_quota_satisfied":eligible,"validation_and_spent_exam_exclusion_verified":False,
       "panel_frozen":False,"exam_admitted":False,"promotion_authority":False,
       "reason":"INSUFFICIENT_INDEPENDENT_GROUPS" if not eligible else "VALIDATION_AND_SPENT_EXAM_EXCLUSIONS_NOT_VERIFIED"})
    out=Path("runtime/g68-acquisition/exclusion-audit.json")
    out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:v for k,v in receipt.items() if k!="blocked"},sort_keys=True))
if __name__=="__main__":main()
