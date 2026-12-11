"""R3.6B.6: bounded measured resource economy, advisory only.
Calibration before evaluation; no new labels from repeated demand scenarios.
"""
import json,time,tempfile,math
from pathlib import Path
from statistics import median
from tools.beacon_external_receiver import check,seal
from tools.conductor_resource_routing_r36b4 import source,SOURCES,need
from tools.conductor_resource_learning_r36b5 import baseline,summary
from tools.conductor_organism_observation import gh_read

STRATEGIES=("compute","fetch","prewarm")
COUNTS=(1,3,8)
def bound_fetch(read,event):
    r=source(read,SOURCES[0]);a=source(read,SOURCES[2])
    need(r["sha256"]==event["event_id"] and a["sha256"]==event["ack"] and a["source_result_sha256"]==r["sha256"] and a["result"]==r["payload"],"ACK")
    return a
def timed(fn):
    w=time.perf_counter_ns();c=time.process_time_ns()
    x=fn()
    return x,{"wall_ns":time.perf_counter_ns()-w,"cpu_ns":time.process_time_ns()-c}
def disk_read(path,event):
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<=65536,"CACHE_FILE")
    a=json.loads(path.read_bytes());check(a)
    need(a["sha256"]==event["ack"] and a["source_result_sha256"]==event["event_id"],"CACHE_BINDING")
    return summary(a["result"])
def prewarm(path,read,event):
    a=bound_fetch(read,event)
    with path.open("x",encoding="utf-8") as f:
        json.dump(a,f,sort_keys=True,separators=(",",":"),allow_nan=False)
    return path.stat().st_size
def choose(costs):
    need(set(costs)==set(STRATEGIES) and all(type(x) is int and x>=0 for x in costs.values()),"COSTS")
    return min(STRATEGIES,key=lambda k:(costs[k],STRATEGIES.index(k)))
def estimate(cal,n):
    return {"compute":n*cal["compute"],"fetch":n*cal["fetch"],"prewarm":cal["prewarm_setup"]+n*cal["cache_read"]}
def adaptive_economy_r24(cal, n):
    """Advisory only: compare already authorized exact result routes.
    Neural policy is not admitted; no new acquisition, dispatch or training.
    Point estimates from one calibration are not calibrated confidence bounds.
    """
    need(type(n) is int and 1<=n<=8192,"R24_DEMAND")
    need(set(cal)=={"compute","fetch","prewarm_setup","cache_read"}
         and all(type(x) is int and 0<=x<=10**15 for x in cal.values()),"R24_CALIBRATION")
    costs=estimate(cal,n)
    choice=choose(costs)
    ranked=sorted(costs.values())
    from janus_model.extensions.tachyon_memory_value import profitability_r23
    neural=profitability_r23(costs[choice])
    return seal({"schema":"janus.key.adaptive_economy.r24.plan.v1",
        "demand":n,"estimated_route_wall_ns":costs,"analytic_choice":choice,
        "estimated_best_alternative_margin_ns":ranked[1]-ranked[0],
        "neural_profitability":neural,"neural_route":"ABSTAIN_UNMEASURED",
        "selection_scope":"EXISTING_VERIFIED_RESULT_ROUTES_ONLY",
        "calibrated_uncertainty":False,"mandatory_checks_unchanged":True,
        "execution_authority":False,"training_admission":False,"gs_delta":0})

def adaptive_economy_outcome_r24(plans,rows):
    need(len(plans)==len(rows) and len(rows)>0,"R24_COVERAGE")
    evaluated=[]
    for p,r in zip(plans,rows):
        check(p)
        need(p["demand"]==r["demand"] and p["analytic_choice"]==r["prediction"]
             and r["outputs_match"] is True,"R24_BINDING")
        costs={k:r["cost"][k]["wall_ns"] for k in STRATEGIES}
        best=choose(costs)
        regret=costs[p["analytic_choice"]]-costs[best]
        need(best==r["observed_best"] and regret==r["regret_wall_ns"],"R24_REGRET")
        evaluated.append({"plan_sha256":p["sha256"],"demand":r["demand"],
            "observed_route_wall_ns":costs,"analytic_choice":p["analytic_choice"],
            "observed_best":best,"observed_oracle_saving_ceiling_ns":regret,
            "neural_observed_cost_ns":None,"output_parity":True})
    total=sum(x["observed_oracle_saving_ceiling_ns"] for x in evaluated)
    return seal({"schema":"janus.key.adaptive_economy.r24.result.v1",
        "plans":plans,"rows":evaluated,"analytic_total_regret_ns":total,
        "status":"NO_OBSERVED_NEURAL_HEADROOM_ON_THIS_COHORT" if total==0 else
                 "OBSERVED_ORACLE_HEADROOM_NEURAL_UNMEASURED",
        "scope":"CONTROLLED_DEMAND_ONE_RESOURCE_NOT_UNSEEN_TASKS",
        "neural_training":False,"independent_exam":False,"nimb_ack":None,
        "training_admission":False,"execution_authority":False,"gs_delta":0})

def run(feedback,prior,read=gh_read):
    check(feedback);check(prior)
    out={"schema":"janus.key.r36b6.economy.v1","status":"HOLD","training_rows":0,"tachyon_status":"HOLD_NO_INDEPENDENT_LABELS","production":False,"provider_calls":0,"paid_budget":0,"authority_delta":0,"gs_delta":0}
    try:
        need(prior["status"]=="MATCHED_LOCAL_REUSE_OBSERVED" and feedback["status"]=="VERIFIED_HISTORICAL_RESOURCE_FEEDBACK","PRIOR")
        e=next(x for x in feedback["events"] if x["delivery"]=="VERIFIED_HISTORICAL_ACK")
        need(e["event_id"]==prior["resource_id"] and e["ack"]==prior["receiver_ack"],"RESOURCE")
        target=prior["downstream_output"]
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/"cal.json"
            co,ct=timed(lambda:summary(baseline()[0]))
            fo,ft=timed(lambda:summary(bound_fetch(read,e)["result"]))
            size,st=timed(lambda:prewarm(p,read,e))
            wo,wt=timed(lambda:disk_read(p,e))
            need(co==fo==wo==target,"CAL_OUTPUT")
            cal={"compute":ct["wall_ns"],"fetch":ft["wall_ns"],"prewarm_setup":st["wall_ns"],"cache_read":wt["wall_ns"]}
            plans=[{"demand":n,"predicted_wall_ns":estimate(cal,n),"choice":choose(estimate(cal,n))} for n in COUNTS]
            frozen=seal({"schema":"janus.key.r36b6.advisory_plan.v1","resource_id":e["event_id"],"calibration":cal,"plans":plans,"authority":False})
            # Freeze the plan to disk before measuring evaluation arms.
            with (root/"frozen.json").open("x") as f:json.dump(frozen,f,sort_keys=True)
            print("KEY_R36B6_FROZEN",json.dumps(frozen,sort_keys=True),flush=True)
            r24_plans=[adaptive_economy_r24(cal,n) for n in COUNTS]
            print("ETERNAL_IMMUNITY_R24_FROZEN",json.dumps(r24_plans,sort_keys=True),flush=True)
            rows=[]
            for i,plan in enumerate(plans):
                n=plan["demand"];cost={};cache_bytes=0
                for arm in STRATEGIES[i:]+STRATEGIES[:i]:
                    def trial():
                        nonlocal cache_bytes
                        if arm=="prewarm":
                            dst=root/("eval-"+str(n)+".json");cache_bytes=prewarm(dst,read,e)
                            return [disk_read(dst,e) for _ in range(n)]
                        if arm=="fetch":return [summary(bound_fetch(read,e)["result"]) for _ in range(n)]
                        return [summary(baseline()[0]) for _ in range(n)]
                    results,metrics=timed(trial)
                    need(len(results)==n and all(x==target for x in results),"EVAL_OUTPUT")
                    cost[arm]=metrics
                wall={a:v["wall_ns"] for a,v in cost.items()};best=choose(wall)
                rows.append({"demand":n,"prediction":plan["choice"],"observed_best":best,"cost":cost,"regret_wall_ns":wall[plan["choice"]]-wall[best],"cache_bytes":cache_bytes,"outputs_match":True})
            need(json.loads((root/"frozen.json").read_bytes())==frozen,"PLAN_DRIFT")
        out["adaptive_economy_r24"]=adaptive_economy_outcome_r24(r24_plans,rows)
        print("ETERNAL_IMMUNITY_R24_RESULT",json.dumps(out["adaptive_economy_r24"],sort_keys=True),flush=True)
        out.update(status="MEASURED_THREE_ROUTE_ADVISORY",resource_id=e["event_id"],observation_id=seal({"task":"r36b6-economy-v1","resource":e["event_id"],"ack":e["ack"]})["sha256"],plan=frozen,rows=rows,correct_choices=sum(x["prediction"]==x["observed_best"] for x in rows),total_regret_wall_ns=sum(x["regret_wall_ns"] for x in rows),unique_tasks=1,independent_exam=False,limits=["One fixed historical resource and three controlled demand counts; not production demand","Prewarm cost includes fresh verified acquisition and disk write; fetch repeats actual GitHub reads","Calibration is a deterministic cost baseline, not trained Tachyon","No original I0/ROWAN/AGAPE/AUTODIDACT/NIMB integration or paid credit accounting"])
    except (ValueError,KeyError,TypeError,OSError,StopIteration,AttributeError):
        out["status"]="HOLD_INVALID_OR_UNAVAILABLE"
    return seal(out)
def main():
    import sys
    f=json.loads(Path(sys.argv[1]).read_bytes())["resource_routing_r36b4"]
    prior=json.loads(Path(sys.argv[2]).read_bytes())
    r=run(f,prior)
    Path(sys.argv[3]).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
    print("KEY_R36B6_ECONOMY",json.dumps(r,sort_keys=True),flush=True)
if __name__=="__main__":main()
