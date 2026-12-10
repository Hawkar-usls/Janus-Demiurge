"""R2.8B: evidence intake; measured software interventions, never discovery labels.
Historical exposed holdout is permanently excluded from new training.
No execution of external code, no patch application, no authority or promotion.
"""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from janus_model.extensions import temporal_address as nimb
from daddy_keymaster import broker

SOURCE_RUN=48426860106
SEALS={41:"787aef38f5ebdb4c3fe3d763f708660a4c85d9579569795dbc0ace794f5da2bf",83:"c158ee74254533a6f20c75d00ebdbc00c5a55537497f2b76ef00181224503dc8"}
FAMILY="collection_membership_mutation_during_iteration"
# Intake planning minima, not a scientific pass or a power calculation.
MIN_NEW_FAMILIES=3
MIN_NEW_MODULES=3

def require(ok,msg):
    if not ok: raise ValueError(msg)

def read_report(folder,seed):
    r=json.loads((folder/f"seed{seed}.json").read_bytes())
    require(nimb.verified(r) and r["sha256"]==SEALS[seed] and r["seed"]==seed,"SOURCE_BINDING")
    require(r["production_admission"] is False and r["authority_delta"]==0,"SOURCE_AUTHORITY")
    d=r["r2_6_causal_discovery"]
    require(d["status"]=="BOUNDED_CAUSAL_DISCOVERY_PASS" and d["validation"]["status"]=="HELDOUT_RULE_PASS","SOURCE_VALIDATION")
    return r,d

def pair(source,seed,target,case,features,before,after,rollback,partition):
    require(type(before) is bool and type(after) is bool and type(rollback) is bool,"PAIR_TYPES")
    require(all(type(v) is bool for v in features.values()),"FEATURE_TYPES")
    record={"source_run":SOURCE_RUN,"source_report_sha256":source,"seed":seed,"target":target,
      "defect_family":FAMILY,"case":case,"features":features,"before":before,"after":after,
      "effect":int(after)-int(before),"regression":before and not after,"rollback_exact":rollback,
      "partition":partition,"evidence_scope":"CONTROLLED_EXECUTION_ON_ORIGINAL_COMPONENT",
      "fresh_training_eligible":False}
    return nimb.seal(record)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    policy=broker.check_policy(broker.load(ROOT/"daddy_keymaster/POLICY.json"))
    require(policy["paid_resources"] is False and policy["providers"]["github_actions"]["free_only"] is True,"KEY_POLICY")
    pairs=[]; aggregate=[]
    for seed in (41,83):
        r,d=read_report(a.source,seed)
        for index,row in enumerate(d["observations"]):
            partition=("HISTORICAL_FIT" if index<24 else "HISTORICAL_VALIDATION") if seed==41 else "EXPOSED_RETENTION"
            pairs.append(pair(r["sha256"],seed,"EventBus.emit",row["case"],row["features"],row["before"],row["after"],row["rollback_exact"],partition))
        t=r["r2_4_causal_transfer"]
        require(t["status"]=="ISOLATED_CAUSAL_TRANSFER_PASS" and t["rollback_exact"] is True,"TRANSFER")
        require(len(t["cases"])==len(d["heldout"])==32,"TRANSFER_COUNT")
        for i,(x,h) in enumerate(zip(t["cases"],d["heldout"])):
            b=x["baseline"]; q=x["patched"]
            require(h["features"]==b["features"] and h["observed_effect"]==int(q["correct"])-int(b["correct"]),"PAIR_BINDING")
            pairs.append(pair(r["sha256"],seed,"ModuleIntegrator.update",i,b["features"],b["correct"],q["correct"],t["rollback_exact"],"EXPOSED_HOLDOUT"))
        for t in r["r2_3_experience_selection"]["training_trials"]:
            require(t["rollback_exact"] is True and 0<=t["losses"]<=t["baseline"]<=t["total"] and 0<=t["candidate"]<=t["total"],"AGGREGATE")
            aggregate.append(nimb.seal({"source_report_sha256":r["sha256"],"seed":seed,"scope":"AGGREGATE_ONLY_NOT_INDIVIDUAL_LABELS","trial":t}))
    require(len({r["sha256"] for r in pairs})==len(pairs),"DUPLICATE_PAIR")
    groups={(r["defect_family"],r["target"],tuple(sorted(r["features"].items()))) for r in pairs}
    families={r["defect_family"] for r in pairs}
    modules={r["target"] for r in pairs}
    # Archive prior experiments but never pretend repeated contexts are independent defects.
    ledger=nimb.Ledger()
    parent=ledger.append("GENESIS","historical-pair-index",{"parents":[],"checkpoint_sha256":nimb.digest(SEALS_as_strings()),"evidence_sha256":nimb.digest(pairs),"outcome":"OBSERVED"})
    ledger.append("ADVANCE","aggregate-negative-controls",{"parents":[parent["id"]],"checkpoint_sha256":nimb.digest(pairs),"evidence_sha256":nimb.digest(aggregate),"outcome":"OBSERVED"})
    require(nimb.Ledger(ledger.events).tip==ledger.tip,"NIMB_REPLAY")
    summary={"status":"HOLD_NEW_INDEPENDENT_DEFECTS_REQUIRED","source_run":SOURCE_RUN,
      "paired_observations":len(pairs),"distinct_feature_context_groups":len(groups),
      "historical_defect_families":len(families),"historical_modules":len(modules),
      "aggregate_trials":len(aggregate),"aggregate_regression_trials":sum(r["trial"]["losses"]>0 for r in aggregate),
      "effect_positive":sum(r["effect"]>0 for r in pairs),"effect_zero":sum(r["effect"]==0 for r in pairs),
      "effect_negative":sum(r["effect"]<0 for r in pairs),"new_training_rows":0,
      "fresh_family_minimum":MIN_NEW_FAMILIES,"fresh_module_minimum":MIN_NEW_MODULES,
      "scientific_admission":False,"production_admission":False,"paid_calls":0,"gs_delta":0,
      "key_policy_sha256":broker.sha(policy),"nimb_tip":ledger.tip,"nimb_replay":True}
    report=nimb.seal({"schema":"janus.monkey.recovery_utility.intake.v1","summary":summary,
       "pairs":pairs,"aggregate_trials":aggregate,"nimb_journal":ledger.events,
       "limitations":["Repeated inputs and seeds are not independent defect families.","No actual cost or downstream task utility observed; measured correctness only.","Prior exposed holdouts stay excluded from new training.","AGAPE training and independent EGO SNAP not executed.","Provisional intake minima do not establish statistical sufficiency."]})
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_bytes(nimb.canonical(report)+b"\n")
    print("RECOVERY_UTILITY_INTAKE "+json.dumps(summary,sort_keys=True))

def SEALS_as_strings():
    return {str(k):v for k,v in SEALS.items()}

if __name__=="__main__": main()
