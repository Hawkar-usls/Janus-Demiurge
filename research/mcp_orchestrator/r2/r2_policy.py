"""R2 fixed training batch, no generic dispatch or authority escalation."""
import hashlib,json,re
TASKS=("byte_seed1","digit_seed1","byte_seed2","digit_seed2")
BATCH="P01J_NUMERIC_REPLICATION_R2"
BASE="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
PARENT="a676c52c80a3c7523be7b9acdd2f2cb96f61d5dc7a244da1aff7bd07ceddd668"
ARCHIVE="87f85388e78a2ae0a2704ac7b0060a1abf6570c2"
EXAM="b012e4d3791671de3b0ef95ecf8ad99d0c174d0f3735163ad47a60a652d038da"
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(canonical(x)).hexdigest()
def seal(x):return {**x,"sha256":sha(x)}
def plan(parallelism=2):
    if type(parallelism) is not int or not 1<=parallelism<=2:raise ValueError("PARALLEL_LIMIT")
    return seal({"schema":"janus.mcp.r2.plan","batch":BATCH,"tasks":list(TASKS),"max_parallel":parallelism,"max_jobs":4,"worker_timeout_minutes":12,"steps_per_worker":1800,"base_sha256":BASE,"parent_sha256":PARENT,"archive_commit":ARCHIVE,"exam_sha256":EXAM,"paid_budget_usd":0,"provider_dispatch":False,"production_authority":False,"status":"PLAN_ONLY"})
def run_key(run,attempt,head):
    if type(run) is not int or run<1 or type(attempt) is not int or attempt<1 or not isinstance(head,str) or not re.fullmatch("[a-f0-9]{40}",head):raise ValueError("RUN_ID")
    return str(run)+"/"+str(attempt)
def event(run,attempt,head,phase,details):
    run_key(run,attempt,head)
    if phase not in ("LEASED","FINALIZED","HOLD"):raise ValueError("PHASE")
    return seal({"schema":"janus.mcp.r2.event","run_id":run,"attempt":attempt,"head":head,"batch":BATCH,"phase":phase,"plan_sha256":plan()["sha256"],"details":details,"production_authority":False,"paid_budget_usd":0})
def valid_event(x,run,attempt,head,phase):
    return isinstance(x,dict) and x==event(run,attempt,head,phase,x.get("details"))
def validate_worker(task,r):
    if task not in TASKS or r.get("base_sha256")!=BASE or r.get("composition_parent_sha256")!=PARENT or r.get("exam_sha256")!=EXAM or r.get("production_authority") is not False or r.get("gs_credit")!=0 or r.get("no_runtime_arithmetic") is not True or r.get("predecessor_exact") is not True or r.get("prior_exam_prompts_excluded") is not True:return False
    arms=r.get("arms")
    if not isinstance(arms,list) or len(arms)!=1:return False
    a=arms[0]
    if a.get("arm")!=task or a.get("base_disabled_all_exact") is not True or a.get("previous_disabled_extra_exact") is not True:return False
    phases=a.get("phases",[])
    if [(p.get("stage"),p.get("steps")) for p in phases]!=[("single",600),("double",600),("mixed",600)]:return False
    hashes=r.get("checkpoint_hashes",{})
    return set(hashes)=={task+"_"+p+".pt" for p in ("single","double","mixed")} and all(isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v) for v in hashes.values())
