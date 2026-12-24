"""Read-only bounded live GitHub source discovery, not MAAT evidence admission."""
import json,os,subprocess
from datetime import datetime
from pathlib import Path
from janus_model.extensions import generation67_proof as proof
from janus_model.extensions import g67_prospective_panels as panels

ROOT=Path("runtime/g66-survive-handoff")
REPO="Hawkar-usls/Janus-Demiurge"
def need(ok,why):
    if not ok:raise ValueError(why)
def main():
    need(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")==REPO and os.getenv("GITHUB_REF")=="refs/heads/main","MAIN_ONLY")
    previous=json.loads((ROOT/"panel-readiness.json").read_text())
    need(previous["sha256"]==proof.sha({k:v for k,v in previous.items() if k!="sha256"}),"PREVIOUS_RECEIPT")
    cutoff=panels.utc(previous["candidate_publication_cutoff_utc"])
    result=subprocess.run(["gh","api",f"repos/{REPO}/actions/runs?branch=main&per_page=100"],capture_output=True,text=True,check=True,timeout=35)
    data=json.loads(result.stdout)
    need(isinstance(data.get("workflow_runs"),list) and len(data["workflow_runs"])<=100,"API_BOUND")
    verified=[]
    for run in data["workflow_runs"]:
        if run.get("status")!="completed" or run.get("conclusion") not in ("success","failure"):continue
        if run.get("head_branch")!="main" or run.get("run_attempt")!=1:continue
        if (run.get("repository") or {}).get("full_name")!=REPO:continue
        if (run.get("head_repository") or {}).get("full_name")!=REPO:continue
        if panels.utc(run["created_at"])<=cutoff:continue
        verified.append({"run":run["id"],"head":run["head_sha"],"workflow":run["path"],
                         "created_at":run["created_at"],"conclusion":run["conclusion"]})
    # These are live discovery hints, not independently attested source receipts.
    out={"schema":"janus.g67.live_source_gap.r1",
         "candidate_manifest_sha256":previous["candidate_manifest_sha256"],
         "candidate_publication_cutoff_utc":cutoff.isoformat(),
         "committed_post_candidate_rows":previous["post_candidate_rows"],
         "api_window":100,"api_window_exhaustive":False,
         "live_completed_main_first_attempt_runs":len(verified),
         "live_success_runs":sum(x["conclusion"]=="success" for x in verified),
         "live_failure_runs":sum(x["conclusion"]=="failure" for x in verified),
         "live_discovery_hints":verified,
         "diagnosis":"UNCOMMITTED_LIVE_RUNS_REQUIRE_INDEPENDENT_INTAKE_ATTESTATION" if verified and not previous["post_candidate_rows"] else "NO_DISCOVERY_OR_ALREADY_COMMITTED",
         "raw_job_steps_reverified":False,"source_receipts_created":False,
         "training_admitted":False,"exam_admitted":False,
         "protected_skill_panel":"NOT_AVAILABLE","g67":"HOLD","production_authority":False}
    out["sha256"]=proof.sha(out)
    (ROOT/"live-source-gap.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\\n")
    print("G67_LIVE_SOURCE_GAP="+json.dumps({k:v for k,v in out.items() if k!="live_discovery_hints"},sort_keys=True))
if __name__=="__main__":main()
