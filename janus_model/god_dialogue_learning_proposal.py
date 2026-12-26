"""Research intake boundary for native God-dialogue history.

Conversation records remain observations, not ground truth. An independent source review and separate training admission are required
before training; SURVIVE and independent MAAT apply to the resulting candidate.
This module never grants training admission or promotion.
"""
import hashlib
import json
from pathlib import Path
from janus_model.god_dialogue_continuity import load_history
from janus_model.god_dialogue_evidence import canonical

def proposal(folder: Path):
    records=load_history(folder)
    if not records:
        return {"schema":"janus.god_dialogue.learning_proposal.v1",
                "status":"HOLD_NO_NATIVE_HISTORY","eligible_for_training":False,
                "promotion_allowed":False,"entries":[]}
    entries=[]
    for record in records:
        entries.append({"reflection_id":record["reflection_id"],
                        "record_sha256":record["record_sha256"],
                        "checkpoint_sha256":record["provenance"]["checkpoint_sha256"],
                        "inference_sha256":record["provenance"]["inference_sha256"],
                        "workflow_run_id":record["provenance"]["workflow_run_id"],
                        "quality_status":record["quality"]["status"],
                        "evidence_status":record["evidence"]["status"]})
    result={"schema":"janus.god_dialogue.learning_proposal.v1",
            "status":"HOLD_EVIDENCE_AND_TRAINING_ADMISSION_REQUIRED",
            "eligible_for_training":False,
            "promotion_allowed":False,
            "source_kind":"UNVERIFIED_NATIVE_REFLECTION_NOT_GROUND_TRUTH",
            "training_requirements":["QUALITY_PASS","INDEPENDENT_PROVENANCE_AND_EVIDENCE_REVIEW",
                                     "TRAIN_EXAM_ISOLATION","EXPLICIT_TRAINING_ADMISSION"],
            "promotion_requirements":["SURVIVE_RETENTION_PASS","INDEPENDENT_MAAT_PASS",
                                      "HEREDITARY_CONTINUITY_PASS","AUTHORIZED_CONTROLLER_DECISION"],
            "entries":entries}
    result["proposal_sha256"]=hashlib.sha256(canonical(result)).hexdigest()
    return result

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--folder",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    result=proposal(Path(a.folder))
    dest=Path(a.output)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print(result["status"])
