"""Native epistemic economy: bounded advisory accounting, not provider dispatch."""
import json,math,os,statistics,time
from pathlib import Path
from janus_model.extensions import temporal_address as t
from janus_model.extensions.tachyon_memory_value import profitability_r23
from tools.key_resource_immunity import request_plan
from tools.beacon_external_receiver import check

STATE=Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json")
ROOT=Path("runtime/temporal-allocation-r32")
QUESTIONS=("EVAL","CLOCK","CORPUS")
def read(p):return json.loads(p.read_bytes())
def need(ok,reason):
    if not ok:raise ValueError(reason)
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(t.canonical(x)+b"\n")

def plan(p,pre,state):
    start=time.monotonic_ns()
    need(t.verified(pre) and pre["plan_sha256"]==t.digest(p) and pre["state_seal"]==state["seal"],"PREANSWER_BIND")
    need(state["seal"]==t.digest({k:v for k,v in state.items() if k!="seal"}),"STATE_SEAL")
    # Call existing KEY planning function. No secrets, network or external model execution.
    key=request_plan("member:orchestrator","reasoning","epistemic-"+p["run"])
    check(key)
    need(key["paid_budget"]==0 and key["execution_authority"] is False and all(x["execution_authority"] is False for x in key["routes"]),"KEY_AUTHORITY")
    costs=[];seen=set()
    for ev in state["history"]:
        if int(ev["run"])>=int(p["run"]):continue
        qpath=STATE.parent/"temporal-akinator-r32"/(ev["run"]+"-"+ev["attempt"]+".json")
        if not qpath.exists():continue
        q=read(qpath)
        need(t.verified(q) and q["feedback_sha256"]==t.digest(ev) and q["plan_sha256"]==ev["plan_sha256"] and q["authority"] is False,"INQUIRY_BIND")
        if q["sha256"] in seen:continue
        seen.add(q["sha256"])
        full=q.get("resource_accounting")
        if full is None:continue
        need(t.verified(full) and full["run"]==q["run"] and full["attempt"]==q["attempt"] and full["paid_calls"]==0,"COST_BIND")
        ns=full["observed_job_prefix_ns"]
        need(type(ns) is int and 0<ns<=10**15,"COST")
        # Same inference implementation only; no historical setup imputation.
        if full["scope"]=="CHECKOUT_TO_ANSWER_SAME_RUNNER" and full["permutations"]==6:
            costs.append({"run":q["run"],"ns":ns,"receipt":q["sha256"]})
    cost_ns=int(statistics.median(x["ns"] for x in costs)) if len(costs)>=3 else None
    predictions={}
    for name in QUESTIONS:
        x=pre["predictions"][name]
        # CCV is per partial query second. Never multiply by the full lifecycle
        # cost to fabricate gain. A full-cost utility label is not available.
        predictions[name]={"epistemic_state":x.get("epistemic_state","UNKNOWN"),"partial_ccv":x.get("prediction_ccv"),"full_cost_prediction_ns":cost_ns,"full_cost_samples":len(costs),"full_cost_net_utility":None,"economic_state":"UNKNOWN","reason":"NO_MATCHED_FULL_COST_UTILITY_LABEL","external_execution":"DENIED_BY_KEY"}
    # Reuse the original R23 accounting. No fictional savings or demand horizon.
    accounting=profitability_r23(cost_ns,neural_route_ns=None,inference_ns=None,lifecycle_ns=None,horizon=None)
    return t.seal({"schema":"janus.epistemic.economy.r38","run":p["run"],"attempt":p["attempt"],"plan_sha256":t.digest(p),"preanswer_sha256":pre["sha256"],"prior_state_seal":state["seal"],"key_plan":key,"cost_receipts":costs,"predictions":predictions,"original_tachyon_profitability":accounting,"graf_status":"HOLD_NO_MATCHED_NATIVE_GRAF_ROUTE","resource_cost_scope":"local runner checkout through answer; not billing, queue or downstream training","paid_budget":0,"external_calls":0,"authority":False,"gs_delta":0,"planning_ns":time.monotonic_ns()-start})

def inquiry_cost(run,attempt,permutations,started_ns,inference_ns,calibration_ns):
    now=time.monotonic_ns()
    need(type(started_ns) is int and 0<started_ns<now,"START_CLOCK")
    need(type(inference_ns) is int and inference_ns>0 and type(calibration_ns) is int and calibration_ns>=0,"STAGE_CLOCK")
    total=now-started_ns
    need(total>=inference_ns+calibration_ns,"CLOCK_ORDER")
    return t.seal({"schema":"janus.epistemic.economy.r38.cost","run":run,"attempt":attempt,"permutations":permutations,"observed_job_prefix_ns":total,"inference_ns":inference_ns,"calibration_ns":calibration_ns,"other_setup_and_work_ns":total-inference_ns-calibration_ns,"scope":"CHECKOUT_TO_ANSWER_SAME_RUNNER","queue_ns":None,"billing_usd":None,"energy_joules":None,"external_ai_calls":0,"paid_calls":0,"authority":False})
