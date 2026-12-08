"""R1.1A: finite, non-executing research control plane. No learning or production authority."""
import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from datetime import datetime, timezone

STAGES=("PRECHECK","OBSERVE","CRITIQUE","PROPOSE","FORECAST_SELECT","TRAIN","EVALUATE","DECIDE","MEMORIZE","RECURSE")
ARMS=("FROZEN","HUMAN_SCRIPTED","ORCHESTRATED_FIXED","AUTONOMOUS")
HEX=re.compile(r"[a-f0-9]{64}")
class Hold(Exception): pass
def require(ok,reason):
    if not ok: raise Hold(reason)
def canonical(obj):
    # Restricted deterministic encoding; not advertised as full RFC8785.
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf-8")
def digest(obj): return hashlib.sha256(canonical(obj)).hexdigest()
def is_hash(s): return isinstance(s,str) and HEX.fullmatch(s) is not None
def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def immutable_write(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    b=canonical(data)
    fd,name=tempfile.mkstemp(dir=p.parent)
    try:
        with os.fdopen(fd,"wb") as f: f.write(b);f.flush();os.fsync(f.fileno())
        try: os.link(name,p)
        except FileExistsError: require(p.read_bytes()==b,"IMMUTABLE_CONFLICT")
    finally: os.unlink(name)

def verify_contract(spec):
    require(spec["record_id"]=="JANUS-AUTONOMOUS-GENESIS-R1.1-CLOSED-SELF-IMPROVEMENT-LOOP-2026-12-08","WRONG_SPEC")
    require(tuple(x["id"] for x in spec["state_machine"])==STAGES,"STAGE_DRIFT")
    require(spec["scientific_status"]=="HOLD" and not spec["production_admission"],"AUTHORITY_DRIFT")
    b=spec["constraints"]["budget"]
    require(b["paid_api_calls"]==0 and b["external_llm_decisions"]==0 and b["max_generations"]==10,"BUDGET_DRIFT")
    require(b["max_training_updates_per_arm_per_generation"]==48,"UPDATE_CAP_DRIFT")
    require(set(x["id"] for x in spec["experimental_design"]["arms"])==set(ARMS),"ARM_DRIFT")
    return b

def validate_preflight(req):
    require(req.get("stop") is False,"STOP_OR_UNKNOWN")
    require(req.get("runner")=="github-hosted-public-standard-cpu","RUNNER_UNVERIFIED")
    require(req.get("free_eligibility") is True,"FREE_QUOTA_UNKNOWN")
    require(req.get("paid_calls")==0 and req.get("external_llm_calls")==0,"PROHIBITED_RESOURCE")
    require(req.get("owner_pc") is False,"PC_UNVERIFIED")
    require(req.get("production_write") is False,"PRODUCTION_AUTHORITY")
    require(req.get("generation_index") in range(1,11),"GENERATION_CAP")
    require(req.get("arm") in ARMS,"INVALID_ARM")
    require(is_hash(req.get("parent")),"INVALID_PARENT")
    require(req.get("parent")==req.get("expected_parent"),"STALE_PARENT")
    u=req.get("max_updates");require(type(u) is int and 0<=u<=48,"UPDATE_CAP")
    require(req.get("independent_evaluator") is True,"CUSTODY_UNVERIFIED")
    require(req.get("durable_store") is True,"DURABILITY_UNVERIFIED")
    require(req.get("native_bindings") is True,"NATIVE_BINDINGS_UNVERIFIED")
    return True

def gate_candidate(parent,candidate,receipt,protected):
    require(is_hash(parent) and is_hash(candidate),"INVALID_STATE_DIGEST")
    require(receipt.get("candidate")==candidate and receipt.get("parent")==parent,"EVALUATOR_BINDING")
    require(receipt.get("independent") is True and is_hash(receipt.get("digest")),"EVALUATOR_UNVERIFIED")
    require(type(receipt.get("updates")) is int and 0<=receipt["updates"]<=48,"UPDATE_CAP")
    require(receipt.get("paid_calls")==0 and receipt.get("external_llm_calls")==0,"PROHIBITED_RESOURCE")
    require(receipt.get("safety") is True and receipt.get("retention") is True,"PROTECTED_REGRESSION")
    require(receipt.get("protected_panel")==protected,"PANEL_DRIFT")
    require(receipt.get("improved") is True and candidate!=parent and receipt["updates"]>0,"NO_REAL_IMPROVEMENT")
    return "ACCEPT_RESEARCH"

class Ledger:
    """Local immutable receipt fixture, deliberately not a durable cross-run publisher."""
    def __init__(self,root): self.root=Path(root)
    def record(self,rec):
        require(rec["mode"]=="FIXTURE_ONLY","NO_LIVE_AUTHORITY")
        require(rec["index"] in range(1,11) and rec["arm"] in ARMS,"INDEX_OR_ARM")
        require(re.fullmatch(r"[A-Za-z0-9_-]{1,64}",rec["cohort"]) is not None,"COHORT_ID")
        require(is_hash(rec["parent"]) and is_hash(rec["child"]),"STATE_DIGEST")
        if rec["decision"]!="ACCEPT_RESEARCH": require(rec["parent"]==rec["child"],"ROLLBACK_MISMATCH")
        p=self.root/rec["cohort"]/rec["arm"]/f'{rec["index"]:02}.json'
        if rec["index"]>1:
            prev=p.with_name(f'{rec["index"]-1:02}.json')
            require(prev.is_file(),"MISSING_PREDECESSOR")
            x=load(prev)
            require(digest(x)==rec["previous"] and x["child"]==rec["parent"],"LINEAGE_MISMATCH")
        else: require(rec["previous"] is None,"BAD_GENESIS")
        immutable_write(p,rec);return digest(load(p))

def fixture_transition(req,stage_evidence,root):
    """Only test data. No model execution, scheduler, remote writes, or live promotion."""
    require(req.get("mode")=="FIXTURE_ONLY","NO_LIVE_AUTHORITY")
    validate_preflight(req)
    require(tuple(stage_evidence)==STAGES,"STAGE_ORDER")
    for stage,item in stage_evidence.items():
        require(item.get("fixture") is True and is_hash(item.get("digest")),"INVALID_STAGE_EVIDENCE")
    require(req.get("blind_labels_exposed") is False,"BLIND_LEAK")
    require(req.get("human_override") is False,"HUMAN_OVERRIDE")
    require(req.get("proposal_type") in ("TRAIN_QUESTION","TRAIN_ANSWER","TRAIN_RELATION","TRAIN_JOINT","REPLAY_ADJUST","ABSTAIN"),"INVALID_ACTION")
    require(req.get("forecast_before_training") is True,"FORECAST_LEAK")
    require(req.get("stop_after_training") is False,"STOP")
    parent=req["parent"];candidate=req["candidate"];reason=None
    try: decision=gate_candidate(parent,candidate,req["evaluation"],req["protected_panel"])
    except Hold as ex: decision="REJECT_ROLLBACK";reason=str(ex)
    rec={"mode":"FIXTURE_ONLY","cohort":req["cohort"],"index":req["generation_index"],"arm":req["arm"],
         "parent":parent,"child":candidate if decision=="ACCEPT_RESEARCH" else parent,"previous":req["previous"],
         "decision":decision,"reason":reason,"stages":stage_evidence}
    return rec,Ledger(root).record(rec)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--spec",required=True);p.add_argument("--source-audit",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();spec=load(a.spec);verify_contract(spec);audit=load(a.source_audit)
    names=[x["organ"] for x in spec["architecture"]["organ_contracts"]]
    require(set(names)==set(audit["inventory"]),"INVENTORY_DRIFT")
    # Deliberately hold live loop regardless of source existence.
    report={"stage":"R1.1A","status":"CONTROL_PLANE_DRY_RUN_ONLY","scientific_status":"HOLD",
        "protocol_id":spec["record_id"],"inventory":audit["inventory"],"source_verified":sum(x["source_status"]=="VERIFIED" for x in audit["inventory"].values()),
        "native_runtime_verified":0,"verified_generations":0,"training_updates":0,"gs_delta":0,
        "live_blockers":["native decision endpoints and authenticated runtime receipts not bound","independent evaluator custody not established","durable research state and quota not verified","RFC8785 and cross-run CAS publisher not implemented"],
        "production_admission":False,"workflow_schedule_enabled":False}
    immutable_write(Path(a.out)/"control-plane-report.json",report)
    print("GENESIS_R11A",json.dumps(report,ensure_ascii=False))
if __name__=="__main__": main()
