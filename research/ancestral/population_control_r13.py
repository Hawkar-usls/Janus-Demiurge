"""R1.3 bounded population controller, pure planning and receipt admission.
No live dispatch permission, no external effects; hashes are integrity, not authentication.
A trusted observer supplies observations; experimental records never promote production.
"""
import argparse, copy, datetime as dt, hashlib, json, pathlib, uuid

ROUTES={
    "TOPA":("Hawkar-usls/TOPA","FINITE_P_VS_NP_RESEARCH"),
    "SWARM":("Hawkar-usls/janus-distributed-ai-swarm","SPIRAL_LINEAGE_RESEARCH"),
    "GENESIS":("Hawkar-usls/Janus_Genesis","NATIVE_SUPERVISOR_RESEARCH"),
}
LIMIT=2
LEASE_SECONDS=900
MAX_UPDATES=64
def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(canonical(x)).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def issha(x):
    return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)
def timestamp(x):
    t=dt.datetime.fromisoformat(x.replace("Z","+00:00"))
    require(t.tzinfo is not None,"timezone required")
    return t.timestamp()
def new_registry(observations):
    require(observations["schema"]=="janus.population.observations.r13","schema")
    require(observations["p_vs_np"]=="OPEN" and observations["authority_delta"]==0,"authority")
    agents={}
    for r in observations["agents"]:
        aid=r["agent_id"]; organ=r["organ"]
        require(str(uuid.UUID(aid))==aid and aid not in agents,"duplicate/invalid identity")
        require(organ in ROUTES and r["repo"]==ROUTES[organ][0],"wrong route")
        require(type(r["generation"]) is int and r["generation"]>=0,"generation")
        require(issha(r["cache_sha256"]) and (r["genome_sha256"] is None or issha(r["genome_sha256"])),"digest")
        timestamp(r["observed_utc"])
        agents[aid]={"observation":copy.deepcopy(r),"state":"REFERENCE_OBSERVED",
                     "live_presence":"UNKNOWN","last_served":-1,"lease":None}
    require(len(agents)==len(ROUTES) and {x["observation"]["organ"] for x in agents.values()}==set(ROUTES),"coverage")
    return {"schema":"janus.population.control.r13","epoch":0,"agents":agents,
            "accepted":[],"history":[],"p_vs_np":"OPEN","authority_delta":0}
def plan(state,now,expected_sha,budget=LIMIT):
    require(sha(state)==expected_sha,"stale state")
    require(type(budget) is int and 0<=budget<=LIMIT,"budget")
    require(type(now) is int and now>=0,"clock")
    s=copy.deepcopy(state);epoch=s["epoch"]+1
    # An expired lease is not proof an old remote runner has stopped.
    for a in s["agents"].values():
        if a["lease"] and a["lease"]["expires"]<=now:
            a["state"]="HOLD_EXPIRED_UNRECONCILED"
    active=sum(a["lease"] is not None for a in s["agents"].values())
    available=max(0,min(budget,LIMIT-active))
    candidates=sorted(((aid,a) for aid,a in s["agents"].items()
                       if a["lease"] is None and a["state"]=="REFERENCE_OBSERVED"),
                      key=lambda x:(x[1]["last_served"],x[0]))
    tasks=[]
    for aid,a in candidates[:available]:
        r=a["observation"]
        body={"agent_id":aid,"repo":r["repo"],"organ":r["organ"],"mission":ROUTES[r["organ"]][1],
              "generation":r["generation"],"parent_cache_sha256":r["cache_sha256"],
              "parent_genome_sha256":r["genome_sha256"],"epoch":epoch,"expires":now+LEASE_SECONDS,
              "max_updates":MAX_UPDATES,"p_vs_np":"OPEN","authority_delta":0,
              "dispatch_allowed":False,"mode":"REFERENCE_PLAN_ONLY"}
        task=dict(body,task_id=sha(body))
        a["lease"]=task;a["state"]="PLANNED_NOT_DISPATCHED";a["last_served"]=epoch
        tasks.append(task)
    s["epoch"]=epoch
    s["history"].append({"event":"PLAN","epoch":epoch,"task_ids":[x["task_id"] for x in tasks]})
    return s,tasks
def cancel_plan(state,task_id,expected_sha):
    """Only cancel a plan that has never been dispatched; no remote stop claim."""
    require(sha(state)==expected_sha,"stale state")
    s=copy.deepcopy(state)
    found=[a for a in s["agents"].values() if a["lease"] and a["lease"]["task_id"]==task_id]
    require(len(found)==1,"unknown or replayed task")
    a=found[0]
    require(a["lease"]["dispatch_allowed"] is False and a["state"] in ("PLANNED_NOT_DISPATCHED","HOLD_EXPIRED_UNRECONCILED"),"not cancellable")
    a["lease"]=None;a["state"]="REFERENCE_OBSERVED"
    s["history"].append({"event":"CANCEL_UNSENT_PLAN","task_id":task_id})
    return s
def admit_result(state,receipt,expected_sha):
    # No authorization to execute remote jobs in R1.3. Never accept a fabricated
    # result from a plan that was not sent. A later authenticated transport must
    # explicitly extend this state machine.
    require(sha(state)==expected_sha,"stale state")
    raise ValueError("HOLD_NO_AUTHENTICATED_DISPATCH")
def main():
    p=argparse.ArgumentParser();p.add_argument("--observations",type=pathlib.Path,required=True)
    p.add_argument("--output",type=pathlib.Path,required=True)
    a=p.parse_args()
    s=new_registry(json.loads(a.observations.read_bytes()))
    now=int(max(timestamp(x["observation"]["observed_utc"]) for x in s["agents"].values()))+1
    initial=sha(s);s,tasks=plan(s,now,initial)
    report={"status":"PASS_REFERENCE_PLAN","registered_agents":len(s["agents"]),
            "planned_count":len(tasks),"dispatch_count":0,"live_presence":"UNKNOWN",
            "active_budget":LIMIT,"max_updates_per_task":MAX_UPDATES,
            "before_sha256":initial,"state_sha256":sha(s),"tasks":tasks,"state":s,
            "p_vs_np":"OPEN","production_admission":"HOLD","gs_delta":0}
    a.output.write_bytes(canonical(report))
    print("POPULATION_R13_RESULT",json.dumps({k:v for k,v in report.items() if k not in ("tasks","state")}))
if __name__=="__main__":main()
