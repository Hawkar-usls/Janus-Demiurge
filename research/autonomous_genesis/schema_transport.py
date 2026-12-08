"""Validate exact registry schema and cross-job transport using inert HOLD records.
No native decisions, training, production admission, live state advancement or scheduler.
"""
import argparse, hashlib, json, os, re
from pathlib import Path
from datetime import datetime, timezone
import jsonschema
import rfc8785
SPEC_ID="JANUS-AUTONOMOUS-GENESIS-R1.1-CLOSED-SELF-IMPROVEMENT-LOOP-2026-12-08"
def canon(x):return rfc8785.dumps(x)
def sha(x):return hashlib.sha256(canon(x)).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    b=canon(x)
    with p.open("xb") as f:f.write(b)
def schema(spec):
    if spec["record_id"]!=SPEC_ID:raise ValueError("wrong specification")
    s=spec["generation_record_schema"];jsonschema.Draft202012Validator.check_schema(s)
    return jsonschema.Draft202012Validator(s,format_checker=jsonschema.FormatChecker())
def validate(rec,v,prev=None):
    v.validate(rec)
    if rec["cohort_id"]!="R11A-FIXTURE-ONLY" or rec["status"]!="TECHNICAL_HOLD" or rec["admission_decision"]!="HOLD":raise ValueError("fixture scope")
    if rec["generation_id"]!=f'{rec["cohort_id"]}:{rec["arm"]}:{rec["generation_index"]}':raise ValueError("generation identity")
    if rec["child_state"]!=rec["parent_state"]:raise ValueError("rollback mismatch")
    if rec["resource_budget"]["actual_updates"]!=0 or rec["evidence"] or rec["organ_calls"]:raise ValueError("fixture cannot claim live evidence")
    if rec["selected_deficiency"] is not None or rec["candidate_interventions"] or rec["forecast"] is not None:raise ValueError("fixture cannot claim native decision")
    if rec["execution_result"] is not None or rec["evaluation_result"] is not None or rec["regression_result"] is not None:raise ValueError("fixture cannot claim experiment")
    if prev is None:
        if rec["generation_index"]!=1 or rec["previous_record_sha256"] is not None:raise ValueError("genesis")
    else:
        if (rec["cohort_id"],rec["arm"])!=(prev["cohort_id"],prev["arm"]) or rec["generation_index"]!=prev["generation_index"]+1 or rec["parent_state"]!=prev["child_state"] or rec["previous_record_sha256"]!=sha(prev):raise ValueError("lineage mismatch")
    return sha(rec)
def fixture(i=1,prev=None):
    cohort="R11A-FIXTURE-ONLY";arm="AUTONOMOUS";parent=sha({"fixture":"inert state"}) if prev is None else prev["child_state"]
    return dict(schema_version="1.0",cohort_id=cohort,generation_id=f"{cohort}:{arm}:{i}",generation_index=i,arm=arm,attempt_id=f"fixture-attempt-{i}",parent_state=parent,previous_record_sha256=None if prev is None else sha(prev),observed_deficiencies=[],selected_deficiency=None,candidate_interventions=[],selection_reason=None,forecast=None,resource_budget=dict(paid_calls=0,max_updates=0,actual_updates=0,runner_seconds=0,external_llm_calls=0),execution_result=None,evaluation_result=None,regression_result=None,admission_decision="HOLD",child_state=parent,next_priority=None,organ_calls=[],evidence=[],human_interventions=[],status="TECHNICAL_HOLD",created_at_utc=datetime.now(timezone.utc).isoformat())
def negative_tests(v,first):
    import copy
    tests=[]
    def reject(name,mut,prior=None):
        r=copy.deepcopy(first if prior is None else fixture(2,prior));mut(r)
        try:validate(r,v,prior)
        except (ValueError,jsonschema.ValidationError):tests.append(name);return
        raise AssertionError(name+" not rejected")
    reject("paid_calls",lambda r:r["resource_budget"].update(paid_calls=1))
    reject("external_llm",lambda r:r["resource_budget"].update(external_llm_calls=1))
    reject("extra_property",lambda r:r.update(unknown="bad"))
    reject("bad_hash",lambda r:r.update(parent_state="bad"))
    reject("missing_field",lambda r:r.pop("evidence"))
    reject("invalid_timestamp",lambda r:r.update(created_at_utc="bad"))
    reject("live_accept",lambda r:r.update(admission_decision="ACCEPT_RESEARCH"))
    reject("rollback_mismatch",lambda r:r.update(child_state="0"*64))
    reject("index_over_cap",lambda r:r.update(generation_index=11))
    reject("forged_previous",lambda r:r.update(previous_record_sha256="0"*64),first)
    reject("wrong_parent",lambda r:r.update(parent_state="0"*64,child_state="0"*64),first)
    reject("wrong_identity",lambda r:r.update(generation_id="wrong"))
    reject("invented_execution",lambda r:r.update(execution_result={"trained":True}))
    reject("nonzero_training",lambda r:r["resource_budget"].update(actual_updates=1))
    reject("invented_goal",lambda r:r.update(selected_deficiency="x"))
    return tests
def producer(spec,out):
    v=schema(spec);r=fixture();h=validate(r,v);tests=negative_tests(v,r)
    write(out/"generation-fixture.json",r)
    write(out/"receipt.json",{"mode":"FIXTURE_ONLY","canonical_sha256":h,"spec_sha256":sha(spec),"record_bytes_sha256":hashlib.sha256((out/"generation-fixture.json").read_bytes()).hexdigest(),"run_id":os.environ["GITHUB_RUN_ID"],"job":os.environ["GITHUB_JOB"],"negative_tests":tests})
    write(out/"protocol.json",spec)
    print("SCHEMA_FIXTURE_PRODUCER",json.dumps({"negative_controls":len(tests),"digest":h,"mode":"FIXTURE_ONLY"}))
def consumer(inp,out):
    spec=read(inp/"protocol.json");v=schema(spec);r=read(inp/"generation-fixture.json");receipt=read(inp/"receipt.json")
    if receipt["mode"]!="FIXTURE_ONLY" or receipt["run_id"]!=os.environ["GITHUB_RUN_ID"] or receipt["job"]==os.environ["GITHUB_JOB"]:raise ValueError("job separation")
    if sha(spec)!=receipt["spec_sha256"] or validate(r,v)!=receipt["canonical_sha256"] or hashlib.sha256((inp/"generation-fixture.json").read_bytes()).hexdigest()!=receipt["record_bytes_sha256"]:raise ValueError("transport integrity")
    # Test successor semantics only; no live generation counter is advanced.
    successor=fixture(2,r);h=validate(successor,v,r)
    write(out/"successor-fixture.json",successor)
    report={"stage":"R1.1A.2","mode":"FIXTURE_ONLY","status":"PASS","schema_validation":True,"canonicalization":"RFC8785","negative_controls":receipt["negative_tests"],"producer_job":receipt["job"],"consumer_job":os.environ["GITHUB_JOB"],"same_workflow_run":True,"cross_workflow_persistence":False,"source_runtime_bound":False,"verified_generations":0,"training_updates":0,"scientific_status":"HOLD","gs_delta":0,"successor_fixture_sha256":h,"parent_fixture_sha256":sha(r)}
    write(out/"report.json",report);print("SCHEMA_FIXTURE_CONSUMER",json.dumps(report))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["producer","consumer"]);p.add_argument("--input",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    o=Path(a.out)
    if a.mode=="producer":producer(read(a.input),o)
    else:consumer(Path(a.input),o)
