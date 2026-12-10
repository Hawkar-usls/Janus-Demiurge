"""R13C real workflow outcome intake inside the existing CONDUCTOR.
No synthetic faults, arbitrary code execution, cross-repo write or training admission.
"""
import hashlib,json,os,re,subprocess,sys
from pathlib import Path
from tools.beacon_external_receiver import seal,check,sha
from tools.conductor_organism_observation import gh_read,observe_runs
from tools.key_external_ai_egress import prepare_engineering_advice
from restored.metric_trend_forecaster import MetricTrendForecaster
OUT=Path("demiurge/conductor/state/RUBICON_ORGANIC_FAILURE_R13C.json")
PAIR=(
("Hawkar-usls/Janus-AGAPE",48568981462,48616434502,"7a2ecab03c6933276a313b9f2ccbf71012da4bf41b3ed7a1c56148a5799f6e56"),
("Hawkar-usls/Simptomat",None,48616454809,"b7341386a3fa86560ef806e1e3ac55fa155ce423"),
)
WORKFLOW=".github/workflows/agape-simptomat-tether.yml"
def req(v,msg):
    if not v:raise ValueError(msg)
def meta(repo,rid):
    d=gh_read(f"repos/{repo}/actions/runs/{rid}")
    req(isinstance(d,dict) and d.get("id")==rid and d.get("head_repository",{}).get("full_name")==repo,"RUN_BIND")
    return d
def failures(repo,rid):
    d=gh_read(f"repos/{repo}/actions/runs/{rid}/jobs?per_page=50")
    if not isinstance(d,dict) or not isinstance(d.get("jobs"),list):return {"state":"UNKNOWN","steps":[]}
    return {"state":"OBSERVED","steps":[{"job_id":j["id"],"job":j["name"],"step":s["name"]} for j in d["jobs"] if j.get("conclusion")=="failure" for s in j.get("steps",[]) if s.get("conclusion")=="failure"][:12]}
def repair_receipt():
    rows=[]
    for repo,before,after,head in PAIR:
        d=meta(repo,after)
        req(d.get("head_sha")==head and d.get("head_branch")=="main" and d.get("path")==WORKFLOW and d.get("status")=="completed" and d.get("conclusion")=="success","REPAIR_AFTER")
        b=None
        if before is not None:
            b=meta(repo,before)
            req(b.get("head_branch")=="main" and b.get("path")==WORKFLOW and b.get("conclusion")=="failure","REPAIR_BEFORE")
        rows.append({"repository":repo,"before_run":before,"after_run":after,"after_head":head,"before_conclusion":b.get("conclusion") if b else None,"after_conclusion":"success","before_failed_steps":failures(repo,before) if before else None})
    return {"status":"OPERATOR_ASSISTED_REAL_REPAIR_RUNS_REVERIFIED","rows":rows,"cause":"HISTORIC_UNAUTHENTICATED_GITHUB_API_RATE_LIMIT","mechanism":"SCOPED_AUTHENTICATED_READ_NO_REDIRECT_NO_RETRY","autonomous_repair":False,"independent_snap":False,"weight_training":False,"source_pair_payload_sha256":"f029e8d6d57b53154482b11e3dde6b082884fbf6f1df2fbc7f3770b6a80b9c72","payload_basis":"OPERATOR_OBSERVED_MATCHING_JOB_LOGS_NOT_REDOWNLOADED"}
def main():
    req(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main","MAIN_ONLY")
    obs=json.loads(Path(sys.argv[1]).read_bytes())
    req(obs["schema"]=="janus.demiurge.conductor_organism_observation.v2" and obs["authority_delta"]==0 and obs["dispatch_count"]==0 and obs["member_count"]==len(obs["organs"]),"OBSERVATION")
    prev=None;known=set()
    if OUT.is_file():
        old=json.loads(OUT.read_bytes());check(old);req(old["schema"]=="janus.rubicon.organic_failure.r13c.v1","PREVIOUS")
        prev=old["sha256"];known=set(old["seen_failure_ids"])
    cases=[];dedup=set();covered=set()
    organs=dict(obs["organs"])
    organs["simptomat_explicit_pair"]={"repository":"Hawkar-usls/Simptomat","observation":observe_runs("Hawkar-usls/Simptomat",gh_read)}
    for organ,row in sorted(organs.items()):
        repo=row.get("repository")
        if not isinstance(repo,str) or not re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",repo):continue
        observed=row.get("observation",{})
        if observed.get("state")!="RUN_HISTORY_OBSERVED":continue
        covered.add(repo)
        groups={}
        for r in observed.get("runs",[]):
            if r.get("head_branch")!="main" or r.get("status")!="completed" or r.get("conclusion") not in ("success","failure"):continue
            path=r.get("path")
            if not isinstance(path,str) or not path.startswith(".github/workflows/"):continue
            groups.setdefault(path,[]).append(r)
        for path,series in sorted(groups.items()):
            series.sort(key=lambda r:(r.get("created_at") or "",r["id"]))
            last=series[-1]
            if last["conclusion"]!="failure":continue
            ident=sha({"repo":repo,"id":last["id"],"head":last["head_sha"]})
            if ident in dedup:continue
            dedup.add(ident)
            f=MetricTrendForecaster()
            for r in series:
                forecast=f.step(float(r["conclusion"]=="success"),0.0)
            cases.append({"id":ident,"organ":organ,"repository":repo,"workflow":path,"run_id":last["id"],"head":last["head_sha"],"new_to_ledger":ident not in known,"forecast":forecast,"forecast_scope":"TREND_NOT_CALIBRATED_FAILURE_PROBABILITY","status":"FAILURE_OBSERVED_CAUSE_UNVERIFIED"})
    cases.sort(key=lambda x:(not x["new_to_ledger"],x["repository"],x["workflow"],x["id"]))
    selected=cases[:4]
    for item in selected:
        item["job_observation"]=failures(item["repository"],item["run_id"])
        item["key_plan"]=prepare_engineering_advice("RUBICON","r13c-"+item["id"][:20],{"repository":item["repository"],"workflow":item["workflow"],"run":item["run_id"],"head":item["head"],"job_observation":item["job_observation"]})
        req(item["key_plan"]["execution_authority"] is False and item["key_plan"]["provider_calls"]==0,"KEY")
    try:repair=repair_receipt()
    except (ValueError,KeyError,TypeError):repair={"status":"HOLD_REAL_REPAIR_METADATA_UNAVAILABLE","autonomous_repair":False}
    ids=sorted(known|{x["id"] for x in selected})
    req(len(ids)<=4096,"LEDGER_BOUND")
    r=seal({"schema":"janus.rubicon.organic_failure.r13c.v1","status":"REAL_FAILURE_INTAKE_READY","run_id":os.environ["GITHUB_RUN_ID"],"parent_observation":prev,"manifest_sha":obs["manifest_sha"],"observed_repositories":len(covered),"record_count":len(cases),"selected_count":len(selected),"new_failure_count":sum(x["new_to_ledger"] for x in selected),"selected":selected,"seen_failure_ids":ids,"real_repair":repair,"source_attempt_count":len(selected),"provider_calls":0,"production_authority":False,"training_eligible_count":0,"native_weight_training":False,"gs_delta":0,"organs":{"BEETLE":"HOLD_NATIVE_INTAKE_INTERFACE_NOT_BOUND","SIMPTOMAT":"REAL_TETHER_RUN_OBSERVED","TACHYON":"RESTORED_METRIC_TREND_FORECASTER","RUBICON":"ACTUAL_KEY_PROPOSAL_ROUTE","MonkeyPatcher":"HOLD_NEW_TARGET_NOT_ADMITTED","AGAPE":"REAL_TETHER_RUN_OBSERVED","AUTODIDACT":"HOLD_NO_TARGET_LOCAL_NATIVE_TRAINING_ADMISSION"}})
    OUT.parent.mkdir(parents=True,exist_ok=True);tmp=OUT.with_suffix(".tmp");tmp.write_text(json.dumps(r,sort_keys=True)+"\n");tmp.replace(OUT)
    print("RUBICON_R13C",json.dumps({k:v for k,v in r.items() if k not in ("selected","seen_failure_ids")},sort_keys=True))
if __name__=="__main__":main()
