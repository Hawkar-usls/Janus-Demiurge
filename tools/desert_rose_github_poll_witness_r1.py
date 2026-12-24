"""Desert Rose: bounded, timestamped GitHub observations for TACHYON review.
No model training, no inference of retrocausality, no silent synthetic events.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

SCHEMA = "janus.desert_rose.github_poll_witness.r1"
def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds").replace("+00:00","Z")
def capture(run_id, token, opener=urlopen):
    if not str(run_id).isdigit() or int(run_id) <= 0:
        raise ValueError("INVALID_RUN_ID")
    url = f"https://api.github.com/repos/Hawkar-usls/Janus-Demiurge/actions/runs/{run_id}"
    req = Request(url, headers={"Accept":"application/vnd.github+json",
         "Authorization":f"Bearer {token}","X-GitHub-Api-Version":"2022-11-28"})
    start = utc()
    with opener(req, timeout=25) as response:
        body = response.read(2_000_001)
        if len(body)>2_000_000: raise ValueError("RESPONSE_TOO_LARGE")
        response_date = response.headers.get("Date")
    end = utc()
    payload = json.loads(body)
    if payload.get("id") != int(run_id) or payload.get("repository",{}).get("full_name") != "Hawkar-usls/Janus-Demiurge":
        raise ValueError("SOURCE_IDENTITY_MISMATCH")
    return {"schema":SCHEMA,"run_id":int(run_id),"source_url":url,
        "request_started_utc":start,"response_received_utc":end,
        "github_response_date_header":response_date,
        "clock_source":"runner_system_utc; NTP_offset_not_measured",
        "clock_skew_ms":None,"raw_response_sha256":hashlib.sha256(body).hexdigest(),
        "raw_response_bytes":len(body),"status":payload.get("status"),
        "conclusion":payload.get("conclusion"),"run_created_at":payload.get("created_at"),
        "run_updated_at":payload.get("updated_at"),"run_attempt":payload.get("run_attempt"),
        "operator_action":"READ_ONLY_API_POLL","causal_inference":"NONE",
        "claim_status":"RETROCAUSALITY_UNPROVEN","training_admission":False,
        "tachyon_proposal_status":"REVIEW_ONLY"},body
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",type=int,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    token=os.environ.get("GH_TOKEN")
    if not token: raise ValueError("GH_TOKEN_REQUIRED")
    record,raw=capture(a.run_id,token)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for name,data in (("github_response.raw.json",raw),
                      ("desert_rose_poll.json",(json.dumps(record,sort_keys=True,indent=2)+"\\n").encode())):
        with (a.output_dir/name).open("xb") as f: f.write(data)
    proposal={"schema":"janus.tachyon.desert_rose_observation_proposal.r1",
       "source_run_id":record["run_id"],"source_sha256":record["raw_response_sha256"],
       "source_observation_schema":SCHEMA,"observed_status":record["status"],
       "request_started_utc":record["request_started_utc"],
       "response_received_utc":record["response_received_utc"],
       "status":"PROPOSED_INDEPENDENT_REVIEW","training_admitted":False,
       "gradient_updates":0,"causal_inference":"NONE",
       "retrocause_proven":False,"sealed_exam_excluded":False}
    with (a.output_dir/"tachyon_proposal.json").open("x",encoding="utf8") as f:
        json.dump(proposal,f,sort_keys=True,indent=2);f.write("\\n")
if __name__=="__main__": main()
