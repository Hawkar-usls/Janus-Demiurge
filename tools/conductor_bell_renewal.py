"""BELL renewal of an idle, completed Conductor generation, not failure recovery."""
import argparse,base64,datetime,hashlib,json,os,pathlib,re,subprocess
from tools.conductor_bell_r12 import verify_cycle,digest,ROOT,STATE,CYCLE
from tools.conductor_organism_observation import gh_read
from daddy_keymaster import broker

TARGET="janus-demiurge-conductor.yml"
PROTECTED=(TARGET,"janus-research-spine.yml","janus-native-model.yml","janus-rex-lifecycle.yml","janus-outcome-learning.yml")
ACTIVE={"queued","requested","waiting","pending","in_progress"}
def req(ok,why):
    if not ok:raise ValueError(why)
def epoch(s):return datetime.datetime.fromisoformat(s.replace("Z","+00:00")).timestamp()
def read_file(path,ref):
    x=gh_read(f"repos/{ROOT}/contents/{path}?ref={ref}")
    req(isinstance(x,dict) and x.get("encoding")=="base64","SOURCE_UNKNOWN")
    raw=base64.b64decode("".join(x["content"].split()),validate=True)
    req(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==x["sha"],"BLOB")
    return json.loads(raw)
def inventory():
    result={}
    for workflow in PROTECTED:
        meta=gh_read(f"repos/{ROOT}/actions/workflows/{workflow}")
        req(isinstance(meta,dict) and meta.get("state")=="active" and meta.get("path")==".github/workflows/"+workflow,"WORKFLOW_UNKNOWN")
        # Explicit status filters, so an old active run cannot be hidden by recent completions.
        for status in sorted(ACTIVE):
            x=gh_read(f"repos/{ROOT}/actions/workflows/{meta['id']}/runs?branch=main&status={status}&per_page=1")
            req(isinstance(x,dict) and type(x.get("total_count")) is int,"ACTIVE_UNKNOWN")
            if x["total_count"]>0:return None
        x=gh_read(f"repos/{ROOT}/actions/workflows/{meta['id']}/runs?branch=main&per_page=1")
        req(isinstance(x,dict) and len(x.get("workflow_runs",[]))==1,"LATEST_UNKNOWN")
        row=x["workflow_runs"][0]
        req(row.get("head_branch")=="main" and row.get("path")==".github/workflows/"+workflow,"LATEST_SCOPE")
        if row.get("status")!="completed":return None
        result[workflow]=row
    return result
def inspect():
    if os.environ.get("JANUS_STOP","").lower() not in ("","false","0"):return {"status":"STOP"}
    policy=broker.check_policy(broker.load(pathlib.Path("daddy_keymaster/POLICY.json")))
    req(policy["paid_resources"] is False and policy["providers"]["github_actions"]["free_only"] is True,"KEY_POLICY")
    rows=inventory()
    if rows is None:return {"status":"HOLD_ACTIVE_WORK"}
    last=rows[TARGET]
    if last.get("conclusion")!="success" or last.get("run_attempt")!=1:return {"status":"HOLD_FAILURE_OR_STOP_NEEDS_TASK_ADMISSION"}
    head=gh_read(f"repos/{ROOT}/commits/main")
    req(isinstance(head,dict) and re.fullmatch("[0-9a-f]{40}",head["sha"]),"MAIN_UNKNOWN")
    state=read_file(STATE,head["sha"]);cid=state["last_cycle_id"]
    req(CYCLE.fullmatch(cid),"CYCLE_ID")
    receipt=read_file(f"demiurge/conductor/runs/{cid}.json",head["sha"])
    evidence=verify_cycle(state,receipt)
    # OUROBOROS / AUTONOMY LOOP: bind the continuation to the exact
    # durable predecessor, not to the wake event or a timestamp alone.
    lineage=receipt.get("lineage") or {}
    req(lineage.get("run_id")==str(last["id"]) and lineage.get("run_attempt")=="1","PREDECESSOR_RUN_BIND")
    # Bind last completed workflow to its own persisted receipt, rather than just newest state.
    jobs=gh_read(f"repos/{ROOT}/actions/runs/{last['id']}/jobs?per_page=100")
    req(isinstance(jobs,dict),"JOBS_UNKNOWN")
    conduct=[j for j in jobs.get("jobs",[]) if j.get("name")=="conduct"]
    req(len(conduct)==1 and conduct[0].get("conclusion")=="success","CONDUCT_JOB")
    req(epoch(last["created_at"])<=epoch(receipt["created_at"])<=epoch(last["updated_at"]),"RECEIPT_TIME")
    # CHRONOS: the obligation can be reconstructed after runner loss from
    # the committed state and receipt. A HOLD is not a dispatch or training proof.
    due=epoch(last["updated_at"])+1800
    ready=datetime.datetime.now(datetime.timezone.utc).timestamp()>=due
    obligation={"schema":"janus.ouroboros.continuation.v1",
       "previous_run_id":last["id"],"cycle_id":cid,
       "receipt_sha256":evidence["receipt_sha256"],"state_sha256":digest(state),
       "eligible_after_utc":datetime.datetime.fromtimestamp(due,datetime.timezone.utc).isoformat(),
       "authority_delta":0}
    return {"status":"RENEWAL_CANDIDATE" if ready else "HOLD_COOLDOWN",
       "previous_run_id":last["id"],"cycle_id":cid,
       "receipt_sha256":evidence["receipt_sha256"],"main_sha":head["sha"],
       "continuation":obligation,"continuation_sha256":digest(obligation),"authority_delta":0}
def gh(args):
    return subprocess.run(["gh",*args],capture_output=True,text=True,timeout=30)
def main():
    a=argparse.ArgumentParser();a.add_argument("--execute",action="store_true");a.add_argument("--out",type=pathlib.Path,required=True);v=a.parse_args()
    try:
        report=inspect()
        if v.execute and report["status"]=="RENEWAL_CANDIDATE":
            req(os.environ["GITHUB_REPOSITORY"]==ROOT and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","EXECUTION_SCOPE")
            claim="refs/heads/janus/bell-renewal/"+str(report["previous_run_id"])
            # Atomic create-only Git ref: one claim per completed generation. No retry on ambiguity.
            c=gh(["api","--method","POST",f"repos/{ROOT}/git/refs","-f","ref="+claim,"-f","sha="+report["main_sha"]])
            if c.returncode:report["status"]="HOLD_CLAIM_EXISTS_OR_TRANSPORT_UNKNOWN"
            else:
                current=inspect()
                if current!=report:report["status"]="HOLD_CHANGED_AFTER_CLAIM"
                else:
                    child=gh(["workflow","run",TARGET,"-R",ROOT,"--ref","main","-f","relay_remaining=2"])
                    match=re.fullmatch(r"https://github\.com/"+re.escape(ROOT)+r"/actions/runs/([0-9]+)",child.stdout.strip())
                    if child.returncode==0 and match:report.update(status="RENEWAL_DISPATCH_ACCEPTED",child_run_id=int(match[1]))
                    else:report["status"]="HOLD_DISPATCH_UNCERTAIN_NO_RETRY"
        elif report["status"]=="RENEWAL_CANDIDATE":report["status"]="READ_ONLY_RENEWAL_CANDIDATE"
    except (ValueError,KeyError,TypeError,OSError,subprocess.SubprocessError) as e:
        report={"status":"HOLD_"+type(e).__name__,"reason":str(e) if isinstance(e,ValueError) and re.fullmatch("[A-Z_]+",str(e)) else "UNKNOWN"}
    report.update(schema="janus.bell.renewal.v1",paid_provider_calls=0,authority_delta=0,failure_recovery_authorized=False)
    v.out.parent.mkdir(parents=True,exist_ok=True);v.out.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("BELL_RENEWAL",json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
