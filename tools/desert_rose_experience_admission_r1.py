"""Desert Rose training-experience admission: fail closed, no gradients.

Only a separately verified source-isolation receipt and SURVIVE/MAAT
boundaries can turn an observation into a proposal for a future trainer.
"""
import hashlib
import json
import re

HEX64 = re.compile(r"^[a-f0-9]{64}$")
REQUIRED = {"event_id","event_sha256","source_isolation_sha256","provenance_sha256",
            "source_isolation","provenance","deduplication","exam_boundary",
            "real_observation","candidate_generation","parent_generation"}
PASS = "PASS"

def assess(evidence):
    if not isinstance(evidence, dict) or set(evidence) != REQUIRED:
        raise ValueError("ADMISSION_SCHEMA")
    for key in ("event_sha256","source_isolation_sha256","provenance_sha256"):
        if not isinstance(evidence[key],str) or not HEX64.fullmatch(evidence[key]):
            raise ValueError("ADMISSION_DIGEST")
    if not isinstance(evidence["event_id"],str) or not re.fullmatch(r"[A-Za-z0-9_.:/#-]{1,200}",evidence["event_id"]):
        raise ValueError("EVENT_ID")
    if type(evidence["parent_generation"]) is not int or type(evidence["candidate_generation"]) is not int or evidence["candidate_generation"] != evidence["parent_generation"]+1:
        raise ValueError("GENERATION")
    gates=("source_isolation","provenance","deduplication","exam_boundary")
    for k in gates:
        if evidence[k] not in ("PASS","FAIL","HOLD","UNKNOWN","INVALID","INCONCLUSIVE"):
            raise ValueError("GATE_STATUS")
    if type(evidence["real_observation"]) is not bool:
        raise ValueError("OBSERVATION_TYPE")
    accepted = evidence["real_observation"] and all(evidence[k]==PASS for k in gates)
    return {"schema":"janus.desert_rose.experience_admission.r1",
            "event_id":evidence["event_id"],
            "source_sha256":evidence["event_sha256"],
            "source_isolation_sha256":evidence["source_isolation_sha256"],
            "provenance_sha256":evidence["provenance_sha256"],
            "parent_generation":evidence["parent_generation"],
            "candidate_generation":evidence["candidate_generation"],
            "admission":"ELIGIBLE_FOR_INDEPENDENT_TRAINER_REVIEW" if accepted else "HOLD",
            "reason":"ALL_DECLARED_GATES_PASS" if accepted else "MISSING_OR_FAILED_GATE",
            "training_authority":False,"gradient_updates":0,
            "survive_required":True,"independent_maat_required":True,
            "exam_data_exported":False,"external_ai_calls":0}
