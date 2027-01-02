#!/usr/bin/env python3
"""Fail-closed candidate-only OCEAN grant evaluator. Never authorizes production."""
import argparse, datetime as dt, hashlib, json, pathlib
CHAIN="52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
GENESIS=1692803367
SOURCE_RUN=53197543612
SOURCE_ARTIFACT=18424717691
SOURCE_ZIP="9d9446c9a4904c051eea460cbdcffe2908218c6961c2f13e5b0f1df7d997705c"
HAWKING=35377012
def evaluate(exam, precommit, github_created_at, now):
    reasons=[]
    if exam.get("status")!="PASS_SOURCE_ONLY_OCEAN_HOLD" or exam.get("source_run_id")!=53195726212 or exam.get("source_artifact_id")!=18423073541 or exam.get("verified_rounds")!=[30000000,30000001,30000002] or exam.get("bls_verified_by_pinned_client") is not True or exam.get("hawking101_excluded") is not True:
        reasons.append("SOURCE_EXAM_INVALID")
    p=precommit.get("payload",{})
    canonical=lambda x:json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
    if precommit.get("sha256")!=hashlib.sha256(canonical(p)).hexdigest():reasons.append("PRECOMMIT_HASH_INVALID")
    rounds=p.get("target_rounds",[])
    if (p.get("schema")!="janus.ocean.open_future_009b.v1" or p.get("lane")!="OPEN-FUTURE-009B" or p.get("phase")!="EARLY_PRECOMMIT"
        or p.get("quicknet_hash")!=CHAIN or p.get("quicknet_genesis_unix")!=GENESIS or p.get("quicknet_period_seconds")!=3
        or len(rounds)!=128 or any(type(r)!=int for r in rounds)
        or any(rounds[i]-rounds[i-1]!=20 for i in range(1,len(rounds)))
        or HAWKING in rounds or any(r in (30000000,30000001,30000002) for r in rounds)
        or p.get("future_results_seen") is not False or p.get("postselection_allowed") is not False):
        reasons.append("COHORT_OR_ISOLATION_INVALID")
    # A timestamped list of future rounds is not a complete blind model exam.
    # Require frozen, valid 128 probabilities and their threshold bits.
    probs=p.get("probability_1")
    bits=p.get("bits")
    if (p.get("model_predictions_frozen") is False or p.get("grant_eligible") is False
        or p.get("forecast_model")=="NONE_ROUND_LIST_ONLY"
        or not isinstance(probs,list) or len(probs)!=128
        or any(type(v) not in (int,float) or not 0<=v<=1 for v in probs)
        or not isinstance(bits,list) or bits!=["1" if v>=0.5 else "0" for v in probs]
        or not isinstance(p.get("frozen_checkpoint_sha256"),str)
        or len(p.get("frozen_checkpoint_sha256",""))!=64):
        reasons.append("FROZEN_MODEL_FORECAST_REQUIRED")
    if not rounds:reasons.append("NO_ROUNDS")
    else:
        first=GENESIS+(rounds[0]-1)*3
        if p.get("first_release_unix")!=first or p.get("last_release_unix")!=GENESIS+(rounds[-1]-1)*3:reasons.append("RELEASE_SCHEDULE_INVALID")
        if now>=first-21600:reasons.append("NOT_SIX_HOURS_FUTURE")
        try:
            created=dt.datetime.fromisoformat(github_created_at.replace("Z","+00:00"))
            if created.utcoffset()!=dt.timedelta(0) or created.timestamp()>=first-21600:reasons.append("GITHUB_PRECOMMIT_TOO_LATE")
        except (ValueError,AttributeError):reasons.append("GITHUB_TIMESTAMP_INVALID")
    # Caller MUST obtain timestamp from GitHub Actions API, not from model/precommit.
    status="CANDIDATE_ONLY_GRANT" if not reasons else "HOLD"
    return {"schema":"janus.future_entropy.candidate_grant.r1","status":status,
      "source_exam_run":SOURCE_RUN,"source_exam_artifact":SOURCE_ARTIFACT,
      "source_exam_zip_sha256":SOURCE_ZIP,"precommit_sha256":precommit.get("sha256"),
      "target_rounds":rounds if status!="HOLD" else [],
      "github_created_at":github_created_at,"reasons":reasons,
      "training_authorized":status=="CANDIDATE_ONLY_GRANT",
      "candidate_only":True,"inheritance_authorized":False,"production_authorized":False,
      "champion_promotion_authorized":False,"survive_maat":"REQUIRED_UNCHANGED"}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--exam",required=True);p.add_argument("--precommit",required=True)
    p.add_argument("--github-created-at",required=True);p.add_argument("--output",required=True)
    a=p.parse_args()
    result=evaluate(json.loads(pathlib.Path(a.exam).read_text()),json.loads(pathlib.Path(a.precommit).read_text()),a.github_created_at,dt.datetime.now(dt.timezone.utc).timestamp())
    out=pathlib.Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(result["status"],result["reasons"])
    if result["status"]=="HOLD":raise SystemExit(2)
if __name__=="__main__":main()
