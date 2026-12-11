from __future__ import annotations

import hashlib
import json
from typing import Any

SCHEMA = "janus.ghost_rider_adversarial_challenge.v1"
LANES = (
    "DIRECT_NEGATION",
    "ASSUMPTION_ATTACK",
    "ALTERNATIVE_CAUSAL_STORY",
    "MISSING_EVIDENCE",
)


def _canon(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _clean_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return value.strip()


def prepare_challenge(claim: str, source_ref: str | None = None) -> dict[str, Any]:
    claim = _clean_text("claim", claim)
    body: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "ADVERSARIAL_TASK",
        "claim": claim,
        "source_ref": source_ref,
        "lanes": list(LANES),
        "instructions": {
            "DIRECT_NEGATION": "Construct the strongest plausible case that the claim is false.",
            "ASSUMPTION_ATTACK": "Identify a hidden assumption whose failure would break the claim.",
            "ALTERNATIVE_CAUSAL_STORY": "Construct a materially different explanation for the same observations.",
            "MISSING_EVIDENCE": "State what observation would discriminate the claim from its alternatives.",
        },
        "authority": {
            "synthetic_output_is_evidence": False,
            "writes_truth_memory": False,
            "changes_runtime": False,
            "chooses_conclusion": False,
        },
        "laws": [
            "ADVERSARIAL_GENERATION_NE_EVIDENCE",
            "COUNTERHYPOTHESIS_MUST_BE_TESTABLE",
            "SOURCE_CLAIM_AND_SYNTHETIC_ATTACK_MUST_REMAIN_SEPARATE",
            "NO_TRUTH_DB_PROMOTION_WITHOUT_INDEPENDENT_EVIDENCE",
        ],
    }
    body["challenge_sha256"] = hashlib.sha256(_canon(body)).hexdigest()
    return body


def seal_candidate(challenge: dict[str, Any], lane: str, candidate_text: str) -> dict[str, Any]:
    if not isinstance(challenge, dict) or challenge.get("schema") != SCHEMA:
        raise ValueError("challenge must be a Ghost Rider challenge receipt")
    body = {k: v for k, v in challenge.items() if k != "challenge_sha256"}
    if (challenge.get("challenge_sha256") != hashlib.sha256(_canon(body)).hexdigest()
            or challenge.get("status") != "ADVERSARIAL_TASK"
            or challenge != prepare_challenge(challenge.get("claim"), challenge.get("source_ref"))):
        raise ValueError("challenge identity mismatch")
    if lane not in LANES:
        raise ValueError("unknown adversarial lane")
    candidate_text = _clean_text("candidate_text", candidate_text)
    body: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "ADVERSARIAL_CANDIDATE_NOT_EVIDENCE",
        "challenge_sha256": challenge.get("challenge_sha256"),
        "claim": challenge.get("claim"),
        "lane": lane,
        "candidate_text": candidate_text,
        "authority": {
            "candidate_is_fact": False,
            "candidate_is_refutation": False,
            "writes_truth_memory": False,
            "changes_runtime": False,
        },
        "next_gate": "TEST_CANDIDATE_AGAINST_INDEPENDENT_EVIDENCE",
    }
    body["candidate_sha256"] = hashlib.sha256(_canon(body)).hexdigest()
    return body


# R1: original challenger, grounded in actual PHYSARIUS R2.9 evidence.
# The historical receipt is an input, not a new experiment or a training label.
R1_SOURCE_BLOB = "1eb521338be9417ae2e9b611fe94a65685d388bb"
R1_CYCLE_SHA = "7364d9903996a8be5bd5eb97d8305873fb6c45baecdeb449178c51b6c0c4fbfd"

def _check_receipt(value):
    if type(value) is not dict:
        raise ValueError("receipt type")
    payload = {k:v for k,v in value.items() if k!="sha256"}
    if value.get("sha256") != hashlib.sha256(_canon(payload)).hexdigest():
        raise ValueError("receipt seal")
    return value

def challenge_vascular_r1(raw: bytes):
    if not isinstance(raw,bytes) or not 0<len(raw)<=65536:
        raise ValueError("source size")
    if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=R1_SOURCE_BLOB:
        raise ValueError("pinned source blob")
    doc=json.loads(raw)
    if doc.get("schema")!="janus.eternal_immunity.r29.cycle_result.v1" or doc["source"]["run"]!=48847837262:
        raise ValueError("source identity")
    cycle=_check_receipt(doc["result"])
    if (cycle.get("sha256")!=R1_CYCLE_SHA or cycle.get("run")!="48847837262"
            or cycle.get("schema")!="janus.physarius.vascular_transport.r29.cycle.v1"
            or len(cycle["records"])!=3 or cycle["matched_pairs"]!=3
            or cycle["authority_delta"]!=0 or cycle["independent_exam"] is not False):
        raise ValueError("cycle identity")
    observations=[]
    seen=set()
    for item in cycle["records"]:
        r=_check_receipt(item["receipt"])
        p=_check_receipt(r["plan"])
        a,b=r["arms"]["API"],r["arms"]["PHYSARIUS"]
        n=a["document_bytes"]
        if (p["run"]!=cycle["run"] or p["head"]!=cycle["head"]
                or p["repository"] in seen or r["output_parity"] is not True
                or a["status"]!=b["status"] or a["status"]!="VERIFIED"
                or a["sha256"]!=b["sha256"] or n!=b["document_bytes"]
                or type(n) is not int or not 0<n<=65536
                or any(type(x["elapsed_ns"]) is not int or x["elapsed_ns"]<0 for x in (a,b))
                or r["delta_wall_ns"]!=a["elapsed_ns"]-b["elapsed_ns"]):
            raise ValueError("paired evidence")
        seen.add(p["repository"])
        observations.append({"repository":p["repository"],"blob":p["blob"],
            "receipt_sha256":r["sha256"],"document_bytes":n,
            "api_ns":a["elapsed_ns"],"physarius_ns":b["elapsed_ns"],
            "api_minus_physarius_ns":r["delta_wall_ns"]})
    # This is an explicitly proposed overgeneralization to challenge, not a
    # claim attributed to the source report or an invented counterexample.
    claim="PHYSARIUS is slower than the ordinary API for every knowledge acquisition task."
    challenge=prepare_challenge(claim,source_ref="R29:"+cycle["sha256"])
    slower=sum(x["api_minus_physarius_ns"]<0 for x in observations)
    sizes=[x["document_bytes"] for x in observations]
    proposals={
        "DIRECT_NEGATION":("A verified task may exist where PHYSARIUS is faster; "+
            "the measured %d/%d API wins do not prove a universal ordering."%(slower,len(observations)),
            "Freeze a distinct authorized real workload and compare identical output digests and charged costs on both routes."),
        "ASSUMPTION_ATTACK":("The observed latency comparison assumes that three small fixed JSON documents "+
            "represent all knowledge acquisitions (observed size range %d–%d bytes)."%(min(sizes),max(sizes)),
            "Preregister distinct real size and source strata; use identical output requirements, repeated balanced arm order and include setup costs."),
        "ALTERNATIVE_CAUSAL_STORY":("Git startup and repository transport overhead may dominate small-object reads; "+
            "this is an untested explanation, not an observed cause.",
            "Measure setup and transfer separately, with cold and warm conditions on matched real sources; keep failures and cost of retries."),
        "MISSING_EVIDENCE":("The source report has no transport byte counts or full lifecycle charge; "+
            "document bytes cannot establish network cost or total knowledge utility.",
            "Measure actual transferred bytes where available, history restore, verification and application cost; report UNKNOWN when telemetry is unavailable.")
    }
    candidates=[]
    for lane in LANES:
        text,exam=proposals[lane]
        candidates.append({"candidate":seal_candidate(challenge,lane,text),
            "discriminating_exam":exam,"observed_refutation":False,"exam_executed":False})
    out={"schema":"janus.ghost_rider.adversarial_intelligence.r1.v1",
        "source_cycle_sha256":cycle["sha256"],"source_git_blob":R1_SOURCE_BLOB,
        "observations":observations,"challenge":challenge,"candidates":candidates,
        "status":"GROUNDED_RULE_CHALLENGE_CANDIDATES",
        "scope":"REAL_HISTORICAL_MEASUREMENTS_RULE_GENERATED_HYPOTHESES_NOT_EVIDENCE",
        "native_neural_generation":False,"independent_ego_snap":False,
        "akinator_ack":None,"fundamentum_ack":None,"nimb_ack":None,
        "training_admission":False,"authority_delta":0,"gs_delta":0}
    return dict(out,sha256=hashlib.sha256(_canon(out)).hexdigest())

if __name__=="__main__":
    import sys
    from pathlib import Path
    if len(sys.argv)!=3:
        raise SystemExit("usage: ghost_rider_adversarial_challenger SOURCE OUTPUT")
    source=Path(sys.argv[1])
    if source.is_symlink() or not source.is_file() or not 0<source.stat().st_size<=65536:
        raise SystemExit("GHOST_R1_SOURCE_BOUND")
    report=challenge_vascular_r1(source.read_bytes())
    output=Path(sys.argv[2]);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("GHOST_R1_RESULT",json.dumps(report,ensure_ascii=False,sort_keys=True),flush=True)
