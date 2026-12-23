"""Candidate-bound G67 MAAT entry receipt. Never turns missing exams into PASS."""
import json
from pathlib import Path
from janus_model.extensions import generation67_proof as g67
from janus_model.extensions.native_continuity import filehash

SOURCE_RUN = "51458053365"
EXPECTED_CHILD = "f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba"
def main():
    protocol = g67.load_protocol()
    root = Path("runtime/g67-maat-input")
    receipt_path = root / "training-receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    readback = json.loads(Path("runtime/g67-maat/readback.json").read_bytes())
    assert filehash(root / "candidate.pt") == EXPECTED_CHILD
    assert receipt["candidate_checkpoint_sha256"] == EXPECTED_CHILD
    assert receipt["parent_checkpoint_sha256"] == protocol["baseline"]["checkpoint_sha256"]
    assert readback["candidate_checkpoint_sha256"] == EXPECTED_CHILD
    assert readback["source_run"] == SOURCE_RUN
    assert readback["producer_receipt_sha256"] == filehash(receipt_path)
    assert readback["cold_restore"] == "PASS"
    assert readback["protection_capsule_verified"] is True
    assert readback["optimizer_steps"] == 36 and readback["new_trace_records"] == 12
    assert readback["production_authority"] is False
    exams = g67.base_exams()
    if readback["local_retention_alarm"]:
        exams["RETENTION"] = {"status":"FAIL","reason":"INDEPENDENT_FROZEN_LOSS_REGRESSION"}
    status = g67.aggregate(exams)
    report = {
        "schema":"janus.maat.g67.candidate_bound_entry.r1",
        "candidate_sha256":EXPECTED_CHILD,
        "producer_run":SOURCE_RUN,
        "independent_readback_run":readback["exam_run"],
        "producer_receipt_sha256":filehash(receipt_path),
        "independent_readback_sha256":filehash(Path("runtime/g67-maat/readback.json")),
        "protocol_git_blob":g67.PROTOCOL_BLOB,
        "status":status,
        "exams":exams,
        "cold_restore":"PASS",
        "survive_capsule_verified":True,
        "independent_frozen_loss_recomputed":True,
        "prospective_acquisition_application_scored":False,
        "protected_skill_replay_complete":False,
        "descendant_replay_complete":False,
        "autonomous_successor_event_verified":False,
        "full_independent_maat_complete":False,
        "production_authority":False,"gs_delta":0,
    }
    report["sha256"]=g67.sha(report)
    out=Path("runtime/g67-maat/maat-entry.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("G67_MAAT_ENTRY="+json.dumps(report,sort_keys=True))
if __name__=="__main__":
    main()
