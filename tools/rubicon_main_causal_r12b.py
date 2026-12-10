"""Main-only causal routing exam; real RUBICON queue into actual central KEY.
No provider transport, no resource reservation, no authority promotion.
"""
import hashlib,json,os,sys
from pathlib import Path
from tools.key_external_ai_egress import prepare_engineering_advice,require_scope,Hold
from tools.key_copilot_admission_r12a import prepare
from tools.beacon_external_receiver import seal,check
from tools.key_resource_immunity import request_plan

def require(ok,msg):
    if not ok:raise ValueError(msg)
def canon(o):return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
def sha(o):return hashlib.sha256(canon(o)).hexdigest()
def deny(fn):
    try:fn()
    except Hold:return True
    return False

def main():
    require_scope(os.environ)
    original=Path("r12-rubicon.json").read_bytes()
    r=json.loads(original)
    require(r["runtime_head"]=="a8cddb32a6c0098b49647af5329f3338494fa8b9" and r["source_checks"]=="COMMIT_TREE_AND_WORKTREE_BLOB_MATCH" and r["run_id"]==os.environ["GITHUB_RUN_ID"],"SOURCE_SCOPE")
    require(r["automatic_execution"] is False and r["native_admission"] is False and r["authority_delta"]==0,"SOURCE_AUTHORITY")
    queue=r["queue"]["queue"]
    require(len(queue)==3 and len({x["key"] for x in queue})==3,"QUEUE")
    gate=prepare();check(gate)
    require(gate["status"]=="HOLD_BILLING_AND_ROWAN" and gate["provider_calls"]==0,"RESOURCE_GATE")
    rows=[]
    for i,item in enumerate(queue):
        task=f"rubicon-main-r12b-{i}"
        q=prepare_engineering_advice("RUBICON",task,item)
        p=request_plan("module:RUBICON","code",task);check(p)
        require(q["payload_sha256"]==sha(item) and q["paid_budget"]==0 and q["execution_authority"] is False and q["provider_calls"]==0 and q["status"]=="HOLD_BILLING_ROWAN","CENTRAL_GATE")
        require(any(x["provider"]=="github_copilot" and x["execution_authority"] is False for x in p["routes"]),"NAVIGATOR")
        rows.append({"task":task,"proposal_key":item["key"],"payload_sha256":q["payload_sha256"],"central":q,"navigator":p})
    checks={"reject_unapproved_organ":deny(lambda:prepare_engineering_advice("GOLEM","x",{})),
            "reject_invalid_task":deny(lambda:prepare_engineering_advice("RUBICON","../x",{})),
            "reject_oversized_payload":deny(lambda:prepare_engineering_advice("RUBICON","x",{"data":"x"*180001})),
            "reject_wrong_branch":deny(lambda:require_scope({**os.environ,"GITHUB_REF":"refs/heads/research"})),
            "reject_replay_attempt":deny(lambda:require_scope({**os.environ,"GITHUB_RUN_ATTEMPT":"2"})),
            "missing_billing_blocks":gate["billing_verified"] is False and gate["execution_authority"] is False,
            "missing_reservation_blocks":gate["rowan_reservation_commit"] is None and gate["execution_authority"] is False,
            "distinct_request_hashes":len({x["payload_sha256"] for x in rows})==len(rows)}
    require(all(checks.values()),"NEGATIVE_CONTROLS")
    result=seal({"schema":"janus.rubicon.main.causal.r12b.v1","run_id":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"predecessor":"13152fdc8ef9a7800bf40027b4187390cc1fffb7","rubicon_receipt_sha256":hashlib.sha256(original).hexdigest(),"routed":rows,"controls":checks,"gate_sha256":gate["sha256"],"status":"REAL_PROPOSAL_TO_KEY_PLAN_HOLD","provider_calls":0,"actual_credits":None,"production_authority":False,"independent_snap":False,"gs_delta":0})
    Path("r12-main-routing.json").write_text(json.dumps(result,sort_keys=True)+"\n")
    print(json.dumps({"routed":len(rows),"controls":checks,"status":result["status"],"receipt_sha256":result["sha256"]},sort_keys=True))
if __name__=="__main__":main()
