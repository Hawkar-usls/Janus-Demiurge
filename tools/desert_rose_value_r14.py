"""R1.4 prospective value: apply new evidence to actual documentation triage.
No neural promotion or claims of independent attestation from GitHub metadata.
"""
import json,sys
from pathlib import Path
from tools.conductor_organism_observation import gh_read
from tools.desert_rose_bloom_r13 import make_plan,seal,RESULT

SCHEMA="janus.desert_rose.prospective_value.v1"

def freeze(report,plan,result):
    if plan!=make_plan(report) or result.get("schema")!=RESULT or result.get("plan_sha256")!=plan["plan_sha256"] or result.get("source_sha256")!=plan["source_sha256"]:
        raise ValueError("UPSTREAM_BINDING")
    for k in ("authority_delta","dispatch_count","write_count","external_ai_calls","gs_delta","training_rows_admitted"):
        if result.get(k)!=0:raise ValueError("AUTHORITY")
    outcomes={x["id"]:x for x in result["outcomes"]}
    if len(outcomes)!=len(result["outcomes"]) or set(outcomes)!={c["id"] for c in plan["selected"]}:raise ValueError("OUTCOME_IDENTITY")
    rows=[]
    for c in plan["selected"]:
        o=outcomes[c["id"]]
        if o["resolved"]!=1:continue
        rid=o.get("run_id")
        if type(rid) is not int or rid<=0:raise ValueError("RUN_ID")
        prediction="REVIEW_CI_FAILURE" if o["conclusion"] in ("failure","timed_out") else "RECORD_CI_SUCCESS" if o["conclusion"]=="success" else "REVIEW_OTHER_CONCLUSION"
        rows.append({"candidate":c,"run_id":rid,"predicted_triage":prediction,"baseline_triage":"UNKNOWN",
          "claimed_utility":"decision resolution only","learning_admitted":False})
    p={"schema":"janus.desert_rose.prospective_value_plan.v1","bloom_plan_sha256":plan["plan_sha256"],
       "bloom_result_sha256":seal(result),"tasks":rows,"max_queries":6,"authority_delta":0}
    return dict(p,plan_sha256=seal(p))

def evaluate(report,plan,result,p,read=gh_read):
    if p!=freeze(report,plan,result):raise ValueError("PRECOMMIT")
    if len(p["tasks"])>6:raise ValueError("BUDGET")
    tasks=[]
    for t in p["tasks"]:
        c=t["candidate"];rid=t["run_id"]
        # Real operational decision: should an exact-head CI finding enter the
        # documentation review queue? Verify via a separate GET of the run.
        run=read(f"repos/{c['repository']}/actions/runs/{rid}")
        valid=(isinstance(run,dict) and run.get("id")==rid and run.get("head_sha")==c["head_sha"]
            and run.get("path")==".github/workflows/"+c["workflow"]
            and isinstance(run.get("head_repository"),dict)
            and run["head_repository"].get("full_name","").lower()==c["repository"].lower()
            and run.get("status")=="completed")
        observed="UNKNOWN"
        if valid:
            v=run.get("conclusion")
            observed="REVIEW_CI_FAILURE" if v in ("failure","timed_out") else "RECORD_CI_SUCCESS" if v=="success" else "REVIEW_OTHER_CONCLUSION" if v in ("cancelled","skipped","neutral","action_required") else "UNKNOWN"
        resolved=observed!="UNKNOWN"
        matched=resolved and observed==t["predicted_triage"]
        # No false label when evidence inaccessible or changed.
        tasks.append({"candidate_id":c["id"],"repository":c["repository"],"head_sha":c["head_sha"],
          "workflow":c["workflow"],"run_id":rid,"baseline":t["baseline_triage"],
          "predicted":t["predicted_triage"],"observed":observed,
          "decision_resolved":resolved,"prediction_matched":matched if resolved else None,
          "review_action":observed if matched else "HOLD","label_scope":"CI_DOCUMENTATION_TRIAGE_ONLY",
          "training_admitted":False})
    usable=[t for t in tasks if t["decision_resolved"] and t["prediction_matched"]]
    return {"schema":SCHEMA,"plan_sha256":p["plan_sha256"],"status":"MEASURED_TRIAGE_PROXY" if usable else "HOLD_NO_VERIFIED_TASK",
      "tasks":tasks,"actual_requests":len(tasks),"verified_decision_resolutions":len(usable),
      "baseline_resolved":0,"decision_resolution_delta":len(usable),
      "independence":"SAME_GITHUB_SOURCE_SEPARATE_ENDPOINT_NOT_INDEPENDENT",
      "autodidact":{"candidate_rows":len(usable),"admitted_rows":0,"weights_changed":False,
                    "gate":"INDEPENDENT_OUTCOMES_AND_GROUPED_HELDOUT_REQUIRED"},
      "nimb":{"candidate_generation_sha256":seal(tasks),"durable_inheritance":"HOLD_UNATTESTED"},
      "native_tachyon_called":False,"native_agape_called":False,"native_flow_called":False,
      "intellectual_gain":"HOLD","authority_delta":0,"dispatch_count":0,"write_count":0,"external_ai_calls":0,"gs_delta":0}

def self_test():
    from tools.desert_rose_r12 import SCHEMA as R12
    repo="Hawkar-usls/Janus-Demiurge";h="a"*40
    row={"repository":repo,"head_sha":h,"workflow_inventory_known":True,"workflows":["a.yml"],"declared_claims":{},"exact_head_ci":{}}
    r={"schema":R12,"manifest_sha":h,"repositories":[row],"edges":[],"authority_delta":0,"dispatch_count":0,"write_count":0,"external_ai_calls":0,"gs_delta":0}
    p=make_plan(r);c=p["selected"][0]
    o={"schema":RESULT,"plan_sha256":p["plan_sha256"],"source_sha256":p["source_sha256"],"outcomes":[{"id":c["id"],"resolved":1,"run_id":7,"conclusion":"failure"}],"authority_delta":0,"dispatch_count":0,"write_count":0,"external_ai_calls":0,"gs_delta":0,"training_rows_admitted":0}
    f=freeze(r,p,o)
    run={"id":7,"head_sha":h,"path":".github/workflows/a.yml","head_repository":{"full_name":repo},"status":"completed","conclusion":"failure"}
    good=evaluate(r,p,o,f,lambda e:run)
    assert good["verified_decision_resolutions"]==1 and good["autodidact"]["admitted_rows"]==0 and good["gs_delta"]==0
    bad=evaluate(r,p,o,f,lambda e:dict(run,head_sha="b"*40))
    assert bad["verified_decision_resolutions"]==0 and bad["tasks"][0]["observed"]=="UNKNOWN"
    changed=evaluate(r,p,o,f,lambda e:dict(run,conclusion="success"))
    assert changed["verified_decision_resolutions"]==0 and changed["tasks"][0]["review_action"]=="HOLD"
    try:evaluate(r,p,o,dict(f,max_queries=99),lambda e:run)
    except ValueError:pass
    else:raise AssertionError("TAMPER")
    print("DESERT_ROSE_R14_CONTROLS=PASS")

def load(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:self_test()
    elif len(sys.argv)==6 and sys.argv[1]=="freeze":
        p=freeze(*map(load,sys.argv[2:5]));save(sys.argv[5],p);print("DESERT_ROSE_R14_PRECOMMIT",p["plan_sha256"],len(p["tasks"]),flush=True)
    elif len(sys.argv)==7 and sys.argv[1]=="evaluate":
        r=evaluate(*map(load,sys.argv[2:6]));save(sys.argv[6],r);print("DESERT_ROSE_R14_RESULT",r["status"],r["verified_decision_resolutions"],flush=True)
    else:raise SystemExit("expected freeze/evaluate or --self-test")
