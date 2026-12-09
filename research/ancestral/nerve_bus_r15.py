"""R1.5 reference nerve bus: typed routes, pinned run provenance and receipt replay.
No general execution authority, no distributed CAS claim, no new credentials.
"""
import copy,json,pathlib,sys,datetime as dt
from population_control_r13 import ROUTES,new_registry,plan,canonical,sha,require
SRC="Hawkar-usls/Janus-Demiurge"
SWARM=ROUTES["SWARM"][0]
COMMAND_RUN=48267975910
COMMAND_HEAD="e983582d7aa7179e818d0b2d4b9e82cbf392ea05"
COMMAND_COMMIT="964e04d7115469dc7606120b3168c58db5dbc7fe"
COMMAND_SHA="530bf9ac45a3e624962dcf19006c8593ffe1fe9301a4fd13f67ebb19808f6749"
RECEIPT_RUN=48268217888
RECEIPT_HEAD="75d9c4be7975f0dc300892b549cc5b32e9a5c69f"
OPS={"SWARM":"VERIFY_EXISTING_SPIRAL_RESIDENCE",
     "TOPA":"VERIFY_EXISTING_FINITE_RESEARCH_RESIDENCE",
     "GENESIS":"VERIFY_EXISTING_OBJECTIVE_RESIDENCE"}
ROOT=pathlib.Path(__file__).resolve().parents[2]
def metadata(m,repo,run,head,path):
    require(m["id"]==run and m["head_sha"]==head,"run binding")
    require(m["head_repository"]["full_name"]==repo and m["path"]==path,"workflow binding")
    require(m["event"]=="pull_request" and m["run_attempt"]==1,"attempt binding")
    require(m["status"]=="completed" and m["conclusion"]=="success","run incomplete")
def command(c,obs):
    require(c["schema"]=="janus.organ.command.reference.r14","command schema")
    require(c["command_id"]==sha({k:v for k,v in c.items() if k!="command_id"}),"command integrity")
    require(c["source_repo"]==SRC and c["reference_only"] is True and c["authority_delta"]==0,"authority")
    require(c["p_vs_np"]=="OPEN" and c["max_updates"]==0,"scientific or update ceiling")
    t=c["task"];organ=t["organ"]
    require(organ in ROUTES and c["operation"]==OPS[organ],"operation")
    require(c["destination_repo"]==t["repo"]==ROUTES[organ][0],"destination")
    require(t["mission"]==ROUTES[organ][1] and t["dispatch_allowed"] is False and t["mode"]=="REFERENCE_PLAN_ONLY","mission")
    require(t["task_id"]==sha({k:v for k,v in t.items() if k!="task_id"}),"task integrity")
    a=next((r for r in obs["agents"] if r["agent_id"]==c["agent_id"]),None)
    require(a is not None and t["agent_id"]==c["agent_id"] and a["repo"]==t["repo"],"agent")
    require(t["generation"]==a["generation"] and t["parent_cache_sha256"]==a["cache_sha256"] and t["parent_genome_sha256"]==a["genome_sha256"],"parent binding")
    return a
def reconcile(state,c,r,obs,finished):
    a=command(c,obs)
    require(state["schema"]=="janus.nerve.reference.r15","state schema")
    require(c["command_id"] not in state["accepted"],"replay")
    require(c["task"]["expires"]-900<=finished<c["task"]["expires"],"expired")
    require(r["status"]=="PASS_CROSS_REPO_COMMAND_REFERENCE" and r["executed"] is True,"not executed")
    require(r["command_id"]==c["command_id"] and r["source_run"]==int(c["source_run"]) and r["source_commit"]==c["source_commit"],"receipt source")
    require(r["destination"]==a["repo"] and r["agent_id"]==a["agent_id"],"receipt destination")
    require(r["cache_from_prior_run"]==a["run"] and r["same_cache_sha256"]==a["cache_sha256"],"receipt checkpoint")
    require(r["operation"]==c["operation"] and r["learning_updates"]==0,"receipt operation")
    require(r["automatic_artifact_pull"] is True and r["autonomous_trigger"] is False and r["exactly_once_distributed"] is False,"claim ceiling")
    require(r["production_admission"]=="HOLD" and r["p_vs_np"]=="OPEN","receipt authority")
    out=copy.deepcopy(state)
    out["accepted"][c["command_id"]]={"agent_id":a["agent_id"],"receipt_sha256":sha(r),"scope":"REFERENCE_READONLY_EXECUTION","run":RECEIPT_RUN}
    return out
def load(p):
    require(p.stat().st_size<=50000,"oversized input")
    return json.loads(p.read_bytes())
def main():
    d=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2])
    obs=load(ROOT/"research/ancestral/population_observations_r13.json")
    c=load(d/"organ-command.json");r=load(d/"command-r14-receipt.json")
    cm=load(d/"source-run.json");rm=load(d/"receipt-run.json")
    metadata(cm,SRC,COMMAND_RUN,COMMAND_HEAD,".github/workflows/organ-command-r14.yml")
    metadata(rm,SWARM,RECEIPT_RUN,RECEIPT_HEAD,".github/workflows/demiurge-command-r14.yml")
    require(sha(c)==COMMAND_SHA and c["source_commit"]==COMMAND_COMMIT and c["source_run"]==str(COMMAND_RUN),"pinned command")
    # Run completed before expiry is a conservative historical upper bound.
    finished=int(dt.datetime.fromisoformat(rm["updated_at"].replace("Z","+00:00")).timestamp())
    s={"schema":"janus.nerve.reference.r15","accepted":{}}
    result=reconcile(s,c,r,obs,finished)
    try:reconcile(result,c,r,obs,finished)
    except ValueError as e:require(str(e)=="replay","wrong rejection")
    else:raise ValueError("duplicate receipt accepted")
    report={"status":"PASS_REFERENCE_ROUNDTRIP","origin_run":COMMAND_RUN,"receipt_run":RECEIPT_RUN,
        "verified_return":True,"duplicate_receipt_rejected":True,"route_schema_count":len(OPS),
        "verified_remote_routes":1,"live_presence":"UNKNOWN","autonomous_trigger":False,
        "durable_distributed_cas":False,"production_admission":"HOLD","p_vs_np":"OPEN","gs_delta":0,
        "state":result}
    out.write_bytes(canonical(report))
    print("NERVE_R15_RESULT",json.dumps({k:v for k,v in report.items() if k!="state"}))
if __name__=="__main__":main()
