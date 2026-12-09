"""DEMON O: compile versioned JANUS routes into startup eligibility, not execution grants."""
import argparse,json
from pathlib import Path

CORE={"KEY":"RESOURCE_GATE","NIMB":"JSON_MEMORY","anomaly_lab":"TOPA_RESIDENT",
      "sensorimotor_mesh":"SWARM_RESIDENT","simulation_habitat":"GENESIS_RESIDENT"}
def require(cond,label):
    if not cond: raise ValueError(label)
def reachable(start,target,graph,seen=None):
    seen=set() if seen is None else seen
    if start==target:return True
    if start in seen:return False
    seen.add(start)
    return any(reachable(n,target,graph,seen) for n in graph.get(start,()))
def compile_plan(meta,public,budget,residents,nimb):
    cycle=residents["cycle_id"]
    require(budget["cycle_id"]==cycle and nimb["cycle_id"]==cycle,"CROSS_CYCLE_EVIDENCE")
    require(public["authority_delta"]==0 and public["agent_tasks_executed"]==0,"AUTHORITY_DRIFT")
    require(budget["paid_budget"]==0 and budget["providers"]==["public_github_cpu"],"PROVIDER_NOT_ALLOWED")
    require(public["organism_status"]=="HOLD" and nimb["evidence_class"]=="SIMULATION","UNEXPECTED_PROMOTION")
    members=dict(meta["members"])
    by={r["organ"]:r for r in public["members"]}
    for name in by:
        if name not in members:
            m=by[name];members[name]={"class":m["class"],"role":m["role"],"repo":m.get("repo")}
    require(set(by)==set(members) and len(by)==len(public["members"]),"MEMBER_INVENTORY_MISMATCH")
    graph={k:set() for k in members};edges=[];untyped=[]
    for f in meta["flows"]:
        origin=f["from"]
        require(origin in members and f["authority_delta"]==0,"BAD_FLOW")
        for target in f["to"]:
            require(target in members,"UNKNOWN_TARGET")
            # A routing edge is not proof that the sink has a matching typed input.
            declared=set(f["payload"])
            src=set(members[origin].get("emits",()))
            dst=set(members[target].get("consumes",()))
            compatible=sorted(declared & src & dst)
            if not compatible or f.get("requires"):
                untyped.append({"from":origin,"to":target,"reason":"REQUIRES_EXPLICIT_GATE" if f.get("requires") else "NO_TYPED_MATCH"})
                continue
            graph[origin].add(target)
            edges.append({"from":origin,"to":target,"types":compatible})
    for e in edges:
        back=reachable(e["to"],e["from"],graph)
        e["wait_policy"]="MAILBOX_OR_PREVIOUS_RECEIPT" if back else "WAIT_FOR_TYPED_INPUT"
    evidence={"KEY":budget,"NIMB":nimb}
    for k,o in (("anomaly_lab","TOPA"),("sensorimotor_mesh","SWARM"),("simulation_habitat","GENESIS")):
        if o in residents["completed"]:evidence[k]=residents["completed"][o]
    lanes=[]
    for name in ["KEY","NIMB"]+sorted(members):
        receipt=evidence.get(name)
        if receipt:
            status="BOUND_REFERENCE_EXECUTION"
        elif by[name]["status"]=="PASS_READ_ONLY_JSON_CONTRACT":
            status="HOLD_NO_BOUND_RUNTIME_HANDLER"
        else:
            status=by[name]["status"]
        needs=[e for e in edges if e["to"]==name]
        lanes.append({"organ":name,"mode":CORE.get(name,"TYPED_MAILBOX"),"status":status,
                      "requires_key":name!="KEY","data_inputs":needs})
    return {"schema":"janus.demon_o.startup_plan.r1","cycle_id":cycle,"authority_delta":0,
            "public_organ_inventory":len(by),"bound_reference_components":sum(x["status"]=="BOUND_REFERENCE_EXECUTION" for x in lanes),
            "startup":{"order":["KEY_GATE","NIMB_READ_LAST_VERIFIED_STATE","START_ALL_ADMITTED_READY_LANES","PUBLISH_VERIFIED_JSON_RECEIPTS"],
                       "feedback":"An upstream failure only stops dependent work; unbound lanes cannot claim completion.",
                       "rhythm":"asynchronous with single cursor writer and owner STOP"},
            "typed_edges":edges,"unnegotiated_edges":untyped,"lanes":lanes,
            "full_organism_status":"HOLD","external_provider_calls":0}
def main():
    p=argparse.ArgumentParser()
    for x in ("meta","public","key","cycle","nimb","out"):p.add_argument("--"+x,type=Path,required=True)
    a=p.parse_args()
    d=[json.loads(getattr(a,x).read_bytes()) for x in ("meta","public","key","cycle","nimb")]
    out=compile_plan(*d)
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print("JANUS_DEMON_O "+json.dumps({"cycle_id":out["cycle_id"],"public_organ_inventory":out["public_organ_inventory"],
            "bound_reference_components":out["bound_reference_components"],"typed_edges":len(out["typed_edges"]),
            "feedback_edges":sum(x["wait_policy"]=="MAILBOX_OR_PREVIOUS_RECEIPT" for x in out["typed_edges"]),
            "unnegotiated_edges":len(out["unnegotiated_edges"]),"status":out["full_organism_status"]}),flush=True)
if __name__=="__main__":main()
