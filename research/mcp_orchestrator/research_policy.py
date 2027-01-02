"""Public non-secret R1 policy shared with the private MCP facade.
This module never executes providers, interprets arbitrary commands, or grants admission.
"""
from __future__ import annotations
import hashlib,json,re
from typing import Any
BATCH="P01J_REPRODUCTION_R1"
BASE="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
ARCHIVE="87f85388e78a2ae0a2704ac7b0060a1abf6570c2"
SOURCE="49de95f43fbdc12c02d8e3f134e764b7ab11dd49"
EXAM="b012e4d3791671de3b0ef95ecf8ad99d0c174d0f3735163ad47a60a652d038da"
TASKS={"base":0,"byte_control":11,"digit_grounded":20}
RESOURCE_IDS=("nvidia","openrouter","gemini","cloudflare","cohere","sambanova","vercel","inference","modal","tavily","firecrawl","exa","agentik","steam","huggingface","internet_archive","arxiv","oxarchive","github")
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf-8")
def sha(x):return hashlib.sha256(canonical(x)).hexdigest()
def seal(x):return {**x,"receipt_sha256":sha(x)}
def get_policy():
    return {"schema":"janus.mcp.orchestrator.r1","mode":"PROTECTED_RESEARCH_ONLY","max_parallel_jobs":2,
        "max_jobs":3,"max_minutes_per_job":8,"paid_budget_usd":0,"provider_dispatch":False,
        "production_authority":False,"authority_delta":0,"no_arbitrary_commands":True,
        "no_private_data_egress":True,"no_owner_pc":True,"no_automatic_merge":True,
        "nexus_admission":"EXTERNAL_GATE_NOT_BYPASSED","gs_credit":0}
def resource_catalog():
    return {"schema":"janus.mcp.resource_catalog.r1","source":"KEY R32 registry metadata; NOT live entitlement",
        "registered":len(RESOURCE_IDS),"resources":[{"id":r,"status":"CURRENT_PUBLIC_STANDARD_RUNNER_ONLY" if r=="github" else "HOLD_UNVERIFIED_FREE_ENTITLEMENT","dispatch":False} for r in RESOURCE_IDS],
        "live_external_providers":0,"paid_operations":0,"secrets_returned":False}
def plan_batch(batch_id=BATCH,parallelism=2):
    if batch_id!=BATCH or type(parallelism) is not int or not 1<=parallelism<=2:raise ValueError("BATCH_OR_PARALLELISM_NOT_ALLOWED")
    value={"schema":"janus.mcp.plan.r1","batch_id":BATCH,"repository":"Hawkar-usls/Janus-Demiurge",
        "archive_commit":ARCHIVE,"source_commit":SOURCE,"exam_sha256":EXAM,
        "tasks":[{"id":t,"expected_correct":n,"expected_n":128,"kind":"reproduce_frozen_exam"} for t,n in TASKS.items()],
        "max_parallel":parallelism,"runner":"ubuntu-24.04","timeout_minutes":8,
        "paid_budget_usd":0,"execution_authority":False,"production_authority":False,
        "status":"PLAN_ONLY__NO_DISPATCH"}
    return {**value,"plan_sha256":sha(value)}
def valid_sha(v,n=64):return isinstance(v,str) and re.fullmatch("[0-9a-f]{"+str(n)+"}",v) is not None
def validate_receipts(receipts:list[dict[str,Any]],run_id:int,attempt:int,worker_commit:str):
    if type(run_id) is not int or run_id<1 or type(attempt) is not int or attempt<1 or not valid_sha(worker_commit,40):raise ValueError("INVALID_RUN_IDENTITY")
    if not isinstance(receipts,list) or len(receipts)>3:raise ValueError("RECEIPT_BOUND")
    seen=set();valid=[];errors=[]
    required={"schema","batch_id","task","run_id","attempt","worker_commit","archive_commit","source_commit","exam_sha256","base_sha256",
      "n","correct","raw_match","flags_match","utf8","eos","output_sha256","duration_ms","status","production_authority","receipt_sha256"}
    for r in receipts:
        if not isinstance(r,dict) or set(r)!=required:
            errors.append("SCHEMA");continue
        t=r["task"]
        if not isinstance(t,str) or t not in TASKS or t in seen:errors.append("TASK_OR_REPLAY");continue
        seen.add(t)
        try: integrity=r["receipt_sha256"]==sha({k:v for k,v in r.items() if k!="receipt_sha256"})
        except (ValueError,TypeError):integrity=False
        ok=(integrity and r["schema"]=="janus.mcp.worker.r1" and r["batch_id"]==BATCH
          and type(r["run_id"]) is int and r["run_id"]==run_id and type(r["attempt"]) is int and r["attempt"]==attempt
          and r["worker_commit"]==worker_commit and r["archive_commit"]==ARCHIVE and r["source_commit"]==SOURCE
          and r["exam_sha256"]==EXAM and r["base_sha256"]==BASE and r["production_authority"] is False
          and r["status"]=="REPRODUCED" and r["raw_match"] is True and r["flags_match"] is True
          and type(r["n"]) is int and r["n"]==128 and type(r["correct"]) is int and r["correct"]==TASKS[t]
          and type(r["utf8"]) is int and 0<=r["utf8"]<=128 and type(r["eos"]) is int and 0<=r["eos"]<=128
          and type(r["duration_ms"]) is int and 0<=r["duration_ms"]<=480000 and valid_sha(r["output_sha256"]))
        if ok:valid.append(t)
        else:errors.append("INVALID:"+t)
    missing=sorted(set(TASKS)-set(valid))
    return seal({"schema":"janus.mcp.batch_validation.r1","batch_id":BATCH,"run_id":run_id,"attempt":attempt,
        "worker_commit":worker_commit,"valid_tasks":sorted(valid),"missing":missing,"errors":errors,
        "status":"CONTENT_PASS" if not missing and not errors else "HOLD",
        "authenticity":"NOT_ESTABLISHED_BY_CALLER_SUPPLIED_CONTENT",
        "production_authority":False,"gs_credit":0})
