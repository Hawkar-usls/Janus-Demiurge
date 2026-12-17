"""R3B: paired adaptive, fixed-dose and open-loop LR comparison. Research only.
Reuse the R3 matched trainer, R2C layout and bounded read-only pool observation.
"""
import json, math, sys
from pathlib import Path
import torch
from tools import janus_hash_crystal_fresh_r2c as r2c

base=r2c.base
prior=r2c.prior
registry=r2c.registry
base.OUT=Path("runtime/hash-crystal-artmoney-r3b")
base.PROTOCOL=Path("protocol/JANUS_HASH_CRYSTAL_ARTMONEY_R3B.json")
registry.REGISTRY_COMMIT="dd9c3bd38aee4e353cd0bf7469137f3ad59630e3"
base.r2.REGISTRY_COMMIT=registry.REGISTRY_COMMIT
base.r2.r.REGISTRY_COMMIT=registry.REGISTRY_COMMIT
NEED=base.NEED
PAIR=("ARTMANI_LAYOUT","ARTMONEY_SURVIVE")
FIXED="ARTMONEY_FIXED_HIGH"
RAMP="ARTMONEY_OPEN_LOOP_RAMP"
MATCHED=PAIR+(FIXED,RAMP)
base.ARMS=base.ARMS+(FIXED,RAMP)
# Locked R3 open-loop rates, selected before new pool observation.
OPEN_LOOP=(1.5e-6,1.6200000000000002e-6,1.7496000000000004e-6,1.8895680000000005e-6,
           2.040733440000001e-6,2.203992115200001e-6,2.25e-6,2.25e-6)
FIXED_LR=1.9379866944000004e-6
PRIOR=(
    ("49929910050",Path("runtime/hash-crystal-r3b-prior/r2b")),
    ("49931956119",Path("runtime/hash-crystal-r3b-prior/r2c")),
    ("49994554517",Path("runtime/hash-crystal-r3b-prior/r3")),
)
ROLES=("fresh","replay_fit","protected_held","semantic_held")
SHRINK=.72
EXPAND=1.08
MIN_FACTOR=.25
MAX_FACTOR=1.5

original_protocol=base.protocol
def protocol():
    q=original_protocol()
    NEED(q["design"]["paired_arms"]==list(MATCHED)
         and q["design"]["rate_controls"]=={"fixed_high":FIXED_LR,"open_loop":list(OPEN_LOOP),
             "fixed_basis":"arithmetic_mean_of_R3_open_loop_proposal_rates", "heldout_feedback":False}
         and math.isclose(FIXED_LR,sum(OPEN_LOOP)/len(OPEN_LOOP),rel_tol=1e-14)
         and len(OPEN_LOOP)==base.STEPS
         and q["design"]["adaptive_policy"]=={"base_lr":base.LR,"initial_factor":1,
             "shrink_on_own_fit_rejection":SHRINK,"expand_on_joint_commit":EXPAND,
             "hold_on_other_arm_rejection":1,"min_factor":MIN_FACTOR,"max_factor":MAX_FACTOR,
             "threshold_adaptive_vs_layout":base.RISK,"heldout_feedback":False}
         and q["design"]["fit_risk"]==base.FIT_RISK
         and q["design"]["retention_risk_each_group"]==base.RISK
         and q["replication_of_run"]==[int(run) for run,_ in PRIOR]
         and q["limits"]["production_authority"] is False,"ARTMONEY_R3B_PROTOCOL")
    return q
base.protocol=protocol

def previous():
    evidence=[]
    for run,root in PRIOR:
        plan=base.sealed(root/"plan.json")
        event=base.sealed(root/"event.json")
        NEED(plan["run"]==run and plan["parent"]==base.r2.PARENT
             and base.p.verify(plan["split"]) and event["plan"]==plan["sha256"]
             and event["status"]=="OBSERVED" and event["authority"] is False
             and plan["split"]["source_commit"]!=registry.REGISTRY_COMMIT,
             "PREVIOUS_EVIDENCE_BIND")
        if run=="49994554517":
            exam=base.sealed(root/"exam.json")
            result=base.sealed(root/"result.json")
            NEED(exam["result"]==result["sha256"] and result["plan"]==plan["sha256"]
                 and result["event"]==event["sha256"] and result["authority"] is False
                 and exam["authority"] is False and exam["independent_runner"] is True
                 and exam["paired_comparison"]["learning_rates"][PAIR[1]]==list(OPEN_LOOP),
                 "R3_OPEN_LOOP_SOURCE_BIND")
        evidence.append((plan,event))
    return evidence

def exclusions():
    return {row["sha256"] for plan,_ in previous() for role in ROLES for row in plan["split"][role]}

def excluded_paths():
    return {row["path"] for plan,_ in previous() for role in ROLES for row in plan["split"][role]}

def research_record(path):
    p=path.casefold()
    return any(s in p for s in ("artmoney","artmani","hash-crystal","hash_crystal"))

def fresh_plan(rows,documents,r1_exam):
    excluded=exclusions()
    prior_paths=excluded_paths()
    result=r2c.original_plan_next({h:r for h,r in rows.items()
        if h not in excluded and r["path"] not in prior_paths and not research_record(r["path"])},documents,r1_exam)
    NEED(all(r["sha256"] not in excluded and r["path"] not in prior_paths
             and not research_record(r["path"]) for group in result for r in group),"REUSED_SOURCE")
    return result

registry.plan_next=fresh_plan
base.r2.plan_next=fresh_plan

def distinct_capture():
    event=r2c.old_capture()
    if event["source_hash"] in {e["source_hash"] for _,e in previous()}:
        raise ValueError("DUPLICATE_EVENT")
    return event
prior.capture=distinct_capture

# All four matched arms use exactly R2C's ARTMANI_LAYOUT seed.
def paired_seed(arm,event,name,tensor):
    return r2c.layout_seed(PAIR[0] if arm in MATCHED else arm,event,name,tensor)
base.seed_tensor=paired_seed

def digest_state(obj):
    tree,raw=base.p.pack(obj)
    return base.p.digest(base.p.canonical({"tree":tree,"tensor_bytes":base.p.digest(raw)}))

def initial_match(children,opts,migration):
    signatures={a:{"model":digest_state(dict(children[a].state_dict())),
                   "optimizer":digest_state(opts[a].state_dict()),
                   "new_rows":base.p.digest(base.p.canonical(migration[a]["initialized"]))}
                for a in base.ARMS}
    NEED(all(signatures[a]==signatures[MATCHED[0]] for a in MATCHED),"MATCHED_INIT_DIGEST")
    NEED(all(torch.equal(v,children[a].state_dict()[k]) for a in MATCHED[1:]
             for k,v in children[MATCHED[0]].state_dict().items()),"MATCHED_MODEL_EXACT")
    NEED(len({s["model"] for s in signatures.values()})==len(base.ARMS)-len(MATCHED)+1,"ONLY_DECLARED_MATCHED_IDENTICAL")
    receipt={"matched_group":list(MATCHED),"exact_model_and_adamw":True,"signatures":signatures,
             "optimizer_lr_before_policy":base.LR,"first_proposal_lr":{a:FIXED_LR if a==FIXED else base.LR for a in MATCHED},"shared_proposal_rng":True}
    print("ARTMONEY_R3B_MATCHED_INITIALIZATION",json.dumps(receipt,sort_keys=True),flush=True)
    return receipt
base.initial_match=initial_match

def proposed_lr(arm,i,hist,exposure):
    if arm==FIXED:
        return FIXED_LR
    if arm==RAMP:
        return OPEN_LOOP[i-1]
    if arm!=PAIR[1] or i==1:
        return base.LR
    previous_step=hist[arm][i-2]
    previous_joint=exposure[i-2]["joint_accepted"]
    # Only own previous fit assessment and actual joint commit are input.
    factor=SHRINK if not previous_step["fit_accepted"] else EXPAND if previous_joint else 1.0
    return min(base.LR*MAX_FACTOR,max(base.LR*MIN_FACTOR,previous_step["lr"]*factor))
base.proposed_lr=proposed_lr

def independent_initial_check(q,event,result,parent,old_opt,g,fit):
    # Independent recreation from original G66, recorded event, and frozen plan.
    NEED(event["source_hash"] not in {e["source_hash"] for _,e in previous()},"REPEATED_EVENT_EXAM")
    excluded=exclusions()
    prior_paths=excluded_paths()
    NEED(all(r["sha256"] not in excluded and r["path"] not in prior_paths
             and not research_record(r["path"]) for role in ROLES for r in q["split"][role]),"REPEATED_DOCUMENT_EXAM")
    cfg={**parent.config.to_dict(),"context_length":256,"ff_mult":5}
    probe=base.r2.at(fit[0],0,parent.config.context_length)[0]
    children={};opts={};migration={}
    for arm in base.ARMS:
        children[arm],opts[arm],migration[arm]=base.init_arm(arm,event,parent,old_opt,probe,cfg)
    recreated=initial_match(children,opts,migration)
    NEED(recreated==result["initialization_receipt"],"INDEPENDENT_INITIALIZATION_REPLAY")
    histories={a:result["arms"][a]["fit_history"] for a in base.ARMS}
    accepted=result["accepted_updates_per_arm"]
    final_digests={}
    for arm in base.ARMS:
        NEED(len(histories[arm])==base.STEPS,"LR_HISTORY_LENGTH")
        for i,step in enumerate(histories[arm],1):
            expected=proposed_lr(arm,i,histories,result["exposure"])
            NEED(math.isclose(step["lr"],expected,rel_tol=1e-14,abs_tol=0)
                 and step["fit_accepted"]==result["exposure"][i-1]["individual_fit"][arm],"ADAPTIVE_POLICY_REPLAY")
        row=result["arms"][arm]
        root=base.OUT/arm
        if accepted:
            ident=base.read(root/"continuity/latest.json")["manifest"]["identity"]
            rec=base.sealed(root/"continuity/latest-receipt.json")
            NEED(rec==row["continuity"] and ident["arm"]==arm and ident["plan"]==q["sha256"]
                 and ident["parent"]==base.r2.PARENT and ident["train"]==base.SHA(base.p.canonical(result["exposure"]))
                 and ident["optimizer_step_offset"]==24 and ident["steps"]==accepted,"CONTINUITY_BIND")
            state,manifest=base.c.read(root/"continuity",ident,rec["manifest_sha256"])
            checkpoint,_=base.n.load_checkpoint(root/"candidate.pt",expected_sha256=row["checkpoint_sha256"])
            NEED(manifest["step"]==accepted and manifest["payload_sha256"]==rec["payload_sha256"]
                 and set(checkpoint.state_dict())==set(state["model"])
                 and all(torch.equal(v,state["model"][k]) for k,v in checkpoint.state_dict().items())
                 and all(v["step"].item()==24+accepted for v in state["optimizer"]["state"].values())
                 and state["optimizer"]["param_groups"][0]["lr"]==ident["lr"],"CONTINUITY_STATE")
            final_digests[arm]={"model":digest_state(state["model"]),"optimizer":digest_state(state["optimizer"])}
    # Baseline, adaptive and ramp start with the same rate; fixed-high differs at step one.
    first=histories[PAIR[0]][0]
    NEED(all(first["fit_accepted"]==histories[a][0]["fit_accepted"]
             and first["loss"]==histories[a][0]["loss"] and first["fit"]==histories[a][0]["fit"]
             for a in (PAIR[1],RAMP)),"FIRST_MATCHED_STEP_NOT_IDENTICAL")
    rates={a:[z["lr"] for z in histories[a]] for a in MATCHED}
    schedule_same=all(math.isclose(a,b,rel_tol=1e-14,abs_tol=0) for a,b in zip(rates[PAIR[1]],rates[RAMP]))
    # Only require exact final state when executed LR lists are literally identical.
    exact_same=rates[PAIR[1]]==rates[RAMP]
    if accepted and exact_same:
        NEED(final_digests[PAIR[1]]==final_digests[RAMP],"IDENTICAL_EXECUTION_DIVERGED")
    return {"initialization_recreated":True,"policy_schedule_replayed":True,
            "first_proposal_identical_for_same_lr":True,"continuity_states_checked":len(base.ARMS) if accepted else 0,
            "distinct_prior_runs":[run for run,_ in PRIOR],"learning_rates":rates,
            "accepted_lr_sums":{a:sum(lr for lr,z in zip(rates[a],result["exposure"]) if z["joint_accepted"]) for a in MATCHED},
            "adaptive_equals_open_loop_schedule":schedule_same,
            "exactly_same_schedule_final_state_equal":bool(accepted and exact_same and final_digests[PAIR[1]]==final_digests[RAMP]) if accepted and exact_same else None,
            "final_state_digests":final_digests}
base.independent_initial_check=independent_initial_check

def comparison(result,outcomes,initial_check):
    adaptive=outcomes[PAIR[1]]
    controls=(PAIR[0],FIXED,RAMP)
    deltas={a:adaptive["semantic_nll_gain"]-outcomes[a]["semantic_nll_gain"] for a in controls}
    anchor_deltas={a:adaptive["anchor_regression"]-outcomes[a]["anchor_regression"] for a in controls}
    retain=all(outcomes[a]["retention_pass"] for a in MATCHED)
    differed=not initial_check["adaptive_equals_open_loop_schedule"]
    threshold=base.RISK
    # Identical open-loop execution is not evidence of the value of feedback.
    return {**initial_check,"semantic_gain_delta_adaptive_minus":deltas,
            "anchor_regression_delta_adaptive_minus":anchor_deltas,
            "all_matched_retention_pass":retain,"predeclared_effect_threshold":threshold,
            "adaptive_distinct_from_open_loop":differed,
            "nll_effect_screen":bool(result["accepted_updates_per_arm"] and differed and retain
                and all(delta>=threshold for delta in deltas.values())),
            "single_event_positive_screen":bool(result["accepted_updates_per_arm"] and differed and retain
                and all(delta>=threshold for delta in deltas.values())
                and adaptive["functional_acquisition_pass"]),
            "replication_required":True,"production_authority":False}
base.independent_comparison=comparison

def exam():
    base.exam()
    result=base.sealed(base.OUT/"exam.json")
    if "paired_comparison" in result:
        print("ARTMONEY_R3B_MATCHED_EXAM",json.dumps(result["paired_comparison"],sort_keys=True),flush=True)

if __name__=="__main__":
    {"freeze":base.freeze,"observe":prior.observe,"train":base.train,"exam":exam}[sys.argv[1]]()
