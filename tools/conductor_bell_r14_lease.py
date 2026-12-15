"""BELL R1.4 real-task atomic lease examination, no production dispatch."""
import base64, hashlib, json, os, pathlib, re, subprocess, sys
from tools.beacon_external_receiver import seal, check
from tools.beacon_atomic_cas import git as git_read
from tools.janus_sentinel_mesh_lease import git as git_cas
from tools.conductor_bell_r12 import observe_cycle, ROOT, STATE
from tools.conductor_organism_observation import gh_read
from tools.conductor_bell_r1 import request_id

HIST="bb7f07d254a2f6da4418cca0b2a016633bc8d448"
PERSIST="5fa08bd0d53f4d9840d1361311a3f50428cab289"
CID="demiurge-20261209T232328Z-9afd296d"
CONTEXT="7e115adee9a608963bdb340977254d81e5e3e29c3c74f290d863d40f0ffb485a"
CHECKPOINT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
CLAIM=pathlib.Path("demiurge/bell/r14/exam-claim.json")

def require(ok,reason):
    if not ok: raise ValueError(reason)

def read_file(path,sha):
    obj=gh_read(f"repos/{ROOT}/contents/{path}?ref={sha}")
    require(isinstance(obj,dict) and obj.get("encoding")=="base64","SOURCE_UNKNOWN")
    return json.loads(base64.b64decode("".join(obj["content"].split()),validate=True))

def audit():
    state=read_file(STATE,HIST)
    receipt=read_file(f"demiurge/conductor/runs/{CID}.json",HIST)
    evidence=observe_cycle(state,receipt)
    require(evidence["status"]=="VERIFIED_CHILD_FAILURE" and evidence["failed_run_id"]==48430002400,"HISTORICAL_FAILURE")
    saved=read_file("janus_model/state/JANUS_RESEARCH_SPINE.json",PERSIST)
    require(saved["status"]=="READY" and saved["context_sha256"]==CONTEXT,"NIMB_CONTEXT_BINDING")
    policy=read_file("demiurge/JANUS_CONDUCTOR_POLICY.json",HIST)["resource_policy"]
    require(policy["runner"]=="github-hosted-linux-standard" and policy["paid_provider_calls"] is False and policy["external_model_calls"] is False,"KEY_RESOURCE_POLICY")
    cp=pathlib.Path("janus_model/checkpoints/promoted.pt")
    require(cp.is_file() and not cp.is_symlink() and hashlib.sha256(cp.read_bytes()).hexdigest()==CHECKPOINT,"NIMB_INCUMBENT")
    head=gh_read(f"repos/{ROOT}/commits/main")
    require(isinstance(head,dict) and re.fullmatch("[a-f0-9]{40}",head["sha"]),"LIVE_HEAD_UNKNOWN")
    latest=read_file(STATE,head["sha"])
    # A later cycle is not proof of exact resumption, but invalidates a stale lease.
    superseded=latest["last_cycle_id"]!=CID
    task={"target":"orchestrator","failed_run_id":48430002400,"cycle_id":CID,
          "context_sha256":CONTEXT,"context_commit":PERSIST,"checkpoint_sha256":CHECKPOINT}
    return seal({"schema":"janus.bell.r14.task_audit.v1","task":task,
        "bell_id":request_id("6e7ea10c106ee385fd3fd8b628fda13a20fcce19","orchestrator",CID,0,48430002400),
        "evidence":evidence,"live_cycle_id":latest["last_cycle_id"],"superseded":superseded,
        "resource_policy":policy,"production_status":"HOLD_STALE_GENERATION" if superseded else "HOLD_NO_RESUME_ADMISSION",
        "dispatch_authorized":False,"paid_budget":0,"authority_delta":0})

def scope():
    require(os.environ.get("GITHUB_REPOSITORY")==ROOT and os.environ.get("GITHUB_EVENT_NAME")=="push"
        and os.environ.get("GITHUB_REF")=="refs/heads/feature/bell-r14-atomic-task-lease"
        and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","EXAM_SCOPE")
    rid=os.environ["GITHUB_RUN_ID"]
    require(rid.isdecimal(),"RUN_ID")
    return "refs/heads/janus/bell-r14-exam-"+rid

def git(*args):return git_read(pathlib.Path("."),*args)
def push(commit,ref):return git_cas(["push","origin",commit+":"+ref],os.environ.copy())
def remote(ref):
    rows=git("ls-remote","--exit-code","origin",ref).split()
    require(len(rows)==2 and rows[1]==ref,"EXAM_REF")
    return rows[0]

def main():
    mode=sys.argv[1]
    report=audit()
    check(report)
    print("BELL_R14_AUDIT",json.dumps(report,sort_keys=True),flush=True)
    if mode=="audit":return
    ref=scope()
    parent=os.environ["GITHUB_SHA"]
    require(re.fullmatch("[a-f0-9]{40}",parent) and git("rev-parse","HEAD")==parent,"EXACT_PARENT")
    if mode=="seed":
        require(push(parent,ref) and remote(ref)==parent,"SEED_CAS")
    elif mode=="claim":
        peer=sys.argv[2]
        require(peer in ("operator_hands","observatory"),"PEER")
        # Single resource slot and task identity in one commit. Exam only.
        claim=seal({"schema":"janus.bell.r14.exam_lease.v1","bell_id":report["bell_id"],
            "task":report["task"],"peer":peer,"parent":parent,"run_id":os.environ["GITHUB_RUN_ID"],
            "reserved_runner_slots":1,"max_attempts":1,"paid_budget":0,
            "production":False,"dispatch_authorized":False,"authority_delta":0})
        CLAIM.parent.mkdir(parents=True,exist_ok=True)
        require(not CLAIM.exists(),"CLAIM_EXISTS_IN_BASE")
        CLAIM.write_text(json.dumps(claim,sort_keys=True)+"\n")
        git("add","-f","--",str(CLAIM))
        git("-c","user.name=janus-bell","-c","user.email=janus-bell@users.noreply.github.com","commit","-m","BELL exam claim "+peer)
        commit=git("rev-parse","HEAD")
        require(git("rev-list","--parents","-n","1",commit).split()==[commit,parent],"PARENT")
        won=push(commit,ref)
        print("BELL_R14_CAS_CANDIDATE",json.dumps({"peer":peer,"commit":commit,"won":won,"ref":ref}),flush=True)
        # A rejection is expected only when another valid child of the same parent won.
        git("fetch","origin",ref)
        winner=git("rev-parse","FETCH_HEAD")
        require(winner!=parent and git("rev-list","--parents","-n","1",winner).split()==[winner,parent],"NO_VALID_WINNER")
        require(won==(winner==commit),"CAS_OUTCOME")
    elif mode=="verify":
        git("fetch","origin",ref)
        winner=git("rev-parse","FETCH_HEAD")
        require(remote(ref)==winner and git("rev-list","--parents","-n","1",winner).split()==[winner,parent],"FINAL_PARENT")
        require(git("diff","--name-only",parent,winner).splitlines()==[str(CLAIM)],"PATH_SCOPE")
        record=json.loads(git("show",winner+":"+str(CLAIM)))
        check(record)
        require(record["bell_id"]==report["bell_id"] and record["task"]==report["task"]
            and record["peer"] in ("operator_hands","observatory") and record["reserved_runner_slots"]==record["max_attempts"]==1
            and record["paid_budget"]==record["authority_delta"]==0 and record["production"] is False
            and record["dispatch_authorized"] is False and record["parent"]==parent
            and record["run_id"]==os.environ["GITHUB_RUN_ID"],"LEASE_BINDING")
        result=seal({"schema":"janus.bell.r14.cas_exam.v1","status":"PASS_SINGLE_ATOMIC_EXAM_CLAIM",
          "winner":winner,"claim":record,"live_admission":report["production_status"],
          "actual_task_resume":False,"dispatch_count":0,"paid_calls":0})
        pathlib.Path("runtime").mkdir(exist_ok=True)
        pathlib.Path("runtime/BELL_R14_CAS.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
        print("BELL_R14_CAS_RESULT",json.dumps(result,sort_keys=True),flush=True)
    else:raise ValueError("MODE")
if __name__=="__main__":main()
