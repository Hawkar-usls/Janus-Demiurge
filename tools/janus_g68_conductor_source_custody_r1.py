"""Bounded exact GitHub source custody via existing CONDUCTOR capture, never exam admission."""
import json,os,subprocess
from pathlib import Path
from tools import conductor_live_experience_intake_r1 as intake
from tools import conductor_closed_learning as lane
from tools.beacon_external_receiver import seal,sha
RUNS=(51797393318,51796200891,51794443067)
def api(endpoint):
    return json.loads(subprocess.check_output(["gh","api",endpoint],timeout=25))
def main():
    if os.getenv("GITHUB_ACTIONS")!="true" or os.getenv("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge":
        raise RuntimeError("ACTIONS_ONLY")
    ledger=intake.read(intake.SOURCE)
    rows=[]
    for rid in RUNS:
        m=api(f"repos/{intake.DIRECT_REPO}/actions/runs/{rid}")
        row={"repository":intake.DIRECT_REPO,"run_id":rid,"run_attempt":m["run_attempt"],
          "head":m["head_sha"],"workflow":m["path"],"created_at":m["created_at"],
          "source_conclusion":m["conclusion"]}
        if m["conclusion"]=="failure":
            jobs=api(f"repos/{intake.DIRECT_REPO}/actions/runs/{rid}/attempts/1/jobs?per_page=50")
            failed=[{"job_id":j["id"],"job":j["name"],"step":s["name"]}
                    for j in jobs["jobs"] if j["conclusion"]=="failure"
                    for s in j["steps"] if s["conclusion"]=="failure"]
            row["job_observation"]={"state":"OBSERVED","run_attempt":1,"steps":failed[:12]}
        rows.append(row)
    results=[]
    for row in rows:
        rid=row["run_id"]
        try:
            obj=intake.capture(row,ledger,read_api=api)
            intake.validate_candidate(obj,obj["root"])
            path=intake.ROOT/"candidates"/(obj["root"]+".json")
            already=path.is_file()
            if already:
                old=intake.read(path)
                if old["identity"]!=obj["identity"]:raise ValueError("EXISTING_ROOT_IDENTITY_CONFLICT")
            results.append({"run":rid,"status":"SOURCE_REVERIFIED_PENDING_EXCLUSION",
                "root":obj["root"],"receipt_sha256":obj["sha256"],
                "task_count":len(obj["tasks"]),"already_in_committed_intake":already,
                "source":obj})
        except Exception as exc:
            results.append({"run":rid,"status":"HOLD_SOURCE_VERIFICATION","reason":type(exc).__name__+":"+str(exc)[:160]})
    report=seal({"schema":"janus.g68.conductor_source_custody.r1","rows":results,
      "exam_admitted":False,"training_admitted":False,"promotion_authority":False,
      "reason":"TRAINING_VALIDATION_SPENT_EXAM_DISJOINTNESS_NOT_VERIFIED"})
    out=Path("runtime/g68-acquisition/conductor-source-custody.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"sha256":report["sha256"],"results":[{k:v for k,v in r.items() if k!="source"} for r in results]},sort_keys=True))
if __name__=="__main__":main()
