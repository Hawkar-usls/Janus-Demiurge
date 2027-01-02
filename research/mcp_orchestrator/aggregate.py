"""Validate same-run artifact contents; archive all available evidence, including HOLD."""
import argparse,hashlib,json,os
from pathlib import Path
import research_policy as p
def main():
    a=argparse.ArgumentParser();a.add_argument("--incoming",type=Path,required=True);a.add_argument("--out",type=Path,required=True);args=a.parse_args()
    receipts=[];bad=[]
    run=int(os.environ["GITHUB_RUN_ID"]);attempt=int(os.environ["GITHUB_RUN_ATTEMPT"]);commit=os.environ["WORKER_COMMIT"]
    args.out.mkdir(parents=True,exist_ok=True)
    for task in p.TASKS:
        d=args.incoming/("mcp-r1-"+task+"-"+str(attempt))
        try:
            path=d/"receipt.json";out=d/"outputs.json"
            if path.is_symlink() or out.is_symlink() or path.stat().st_size>20000 or out.stat().st_size>1000000:raise ValueError("BOUND")
            r=json.loads(path.read_text());raw=out.read_bytes()
            if r["task"]!=task or r["output_sha256"]!=hashlib.sha256(raw).hexdigest():raise ValueError("IDENTITY")
            receipts.append(r)
            dst=args.out/task;dst.mkdir(exist_ok=True)
            (dst/"receipt.json").write_bytes(path.read_bytes());(dst/"outputs.json").write_bytes(raw)
        except (OSError,ValueError,KeyError,TypeError):bad.append(task)
    validation=p.validate_receipts(receipts,run,attempt,commit)
    policy_ok=os.environ.get("POLICY_RESULT")=="success"
    workers_ok=os.environ.get("WORKER_RESULT")=="success"
    report=p.seal({"schema":"janus.mcp.r1.aggregate","run_id":run,"attempt":attempt,"worker_commit":commit,
        "validation":validation,"missing_or_corrupt_artifacts":bad,"policy_job_pass":policy_ok,"matrix_jobs_pass":workers_ok,
        "source_binding":"SAME_GITHUB_ACTIONS_RUN_ARTIFACTS","receipt_authentication":"GITHUB_RUN_PROVENANCE_NOT_EXTERNAL_SIGNATURE",
        "status":"CLOUD_BATCH_REPRODUCTION_PASS" if validation["status"]=="CONTENT_PASS" and not bad and policy_ok and workers_ok else "HOLD",
        "new_training":False,"independent_exam":False,"production_authority":False,"gs_credit":0,"paid_provider_calls":0})
    (args.out/"aggregate.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("MCP_R1_AGGREGATE="+json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
