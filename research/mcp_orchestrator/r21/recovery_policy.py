"""Bounded recovery state machine. No network, shell, or dispatch authority."""
import hashlib,json,re
TASKS=("lab_a","lab_b","lab_c","lab_d")
MAX_ATTEMPTS=2
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(canonical(x)).hexdigest()
def seal(x):return {**x,"sha256":sha(x)}
def verify(x):return isinstance(x,dict) and x.get("sha256")==sha({k:v for k,v in x.items() if k!="sha256"})
def policy():
    return {"schema":"janus.mcp.r21.policy","scope":"ISOLATED_RECOVERY_LAB","max_attempts":MAX_ATTEMPTS,"max_tasks":4,"paid_budget_usd":0,"provider_dispatch":False,"production_authority":False,"remote_dispatch":False}
def new(run,attempt,head):
    if type(run) is not int or run<1 or type(attempt) is not int or attempt<1 or not re.fullmatch("[a-f0-9]{40}",head):raise ValueError("IDENTITY")
    return {"schema":"janus.mcp.r21.queue","run":run,"attempt":attempt,"head":head,"tasks":{t:{"state":"READY","attempts":0,"token":None,"result":None,"history":[]} for t in TASKS}}
def check(q):
    assert q["schema"]=="janus.mcp.r21.queue" and set(q["tasks"])==set(TASKS)
    for t,r in q["tasks"].items():
        assert r["state"] in ("READY","LEASED","DONE","FAILED","EXHAUSTED") and 0<=r["attempts"]<=MAX_ATTEMPTS
        assert len(r["history"])<=4
    return q
def claim(q,t):
    check(q);r=q["tasks"][t]
    if r["state"] not in ("READY","FAILED") or r["attempts"]>=MAX_ATTEMPTS:raise ValueError("NOT_CLAIMABLE")
    r["attempts"]+=1;r["state"]="LEASED"
    r["token"]=sha([q["run"],q["attempt"],q["head"],t,r["attempts"]])
    r["history"].append({"event":"CLAIM","attempt":r["attempts"],"token":r["token"]})
    return r["token"]
def finish(q,t,token,ok,result):
    check(q);r=q["tasks"][t]
    if r["state"]!="LEASED" or token!=r["token"] or type(ok) is not bool:raise ValueError("STALE_OR_REPLAY")
    if ok and (not isinstance(result,str) or not re.fullmatch("[a-f0-9]{64}",result)):raise ValueError("RESULT_HASH")
    r["state"]="DONE" if ok else ("EXHAUSTED" if r["attempts"]>=MAX_ATTEMPTS else "FAILED")
    r["result"]=result if ok else None
    r["history"].append({"event":"SUCCESS" if ok else "FAILED","attempt":r["attempts"],"token":token})
def recover(q,t,token,witness):
    # Called only by trusted lab runner after observing actual child exit.
    # Public inputs and elapsed time alone are not recovery authority.
    if witness!="LOCAL_CHILD_EXIT_VERIFIED":raise ValueError("NO_DEATH_PROOF")
    finish(q,t,token,False,None)
def pending(q):
    check(q)
    return [t for t,r in q["tasks"].items() if r["state"] in ("READY","FAILED") and r["attempts"]<MAX_ATTEMPTS]
def inspect_queue(q):
    check(q)
    return {"states":{t:r["state"] for t,r in q["tasks"].items()},"retry_candidates":pending(q),"execution_authority":False}
def reconcile_known(lease,final,run,expected_head):
    # Content-only assessment, callers must establish API and archive origin.
    def valid(e,phase):
        return isinstance(e,dict) and e.get("schema")=="janus.mcp.r2.event" and e.get("phase")==phase and e.get("head")==expected_head and e.get("run_id")==run.get("id") and e.get("attempt")==run.get("run_attempt") and e.get("production_authority") is False and e.get("paid_budget_usd")==0 and verify(e)
    if run.get("head_sha")!=expected_head or not valid(lease,"LEASED"):return {"status":"HOLD_IDENTITY","retry":[]}
    if run.get("status")!="completed":return {"status":"HOLD_ACTIVE_OR_UNKNOWN","retry":[]}
    if valid(final,"FINALIZED") and run.get("conclusion")=="success" and final.get("details",{}).get("training_completed") is True:
        return {"status":"FINALIZED_NO_REPLAY","retry":[]}
    if run.get("conclusion") in ("failure","cancelled","timed_out"):return {"status":"HOLD_TERMINAL_REQUIRES_TASK_EVIDENCE","retry":[]}
    return {"status":"HOLD_MISSING_OR_CONFLICTING_FINAL","retry":[]}
