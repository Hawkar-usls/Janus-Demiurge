"""R3: paired ArtMoney adaptive crystal plasticity. Research only, no promotion.
Reuse R2C layout and owner-authorized read-only observer; fit-only adaptation.
"""
import json, math, sys
from pathlib import Path
import torch
from tools import janus_hash_crystal_fresh_r2c as r2c

base=r2c.base
prior=r2c.prior
registry=r2c.registry
base.OUT=Path("runtime/hash-crystal-artmoney-r3")
base.PROTOCOL=Path("protocol/JANUS_HASH_CRYSTAL_ARTMONEY_R3.json")
registry.REGISTRY_COMMIT="8836521c7e84e3c4566a729c84d8f55509c3e5a8"
base.r2.REGISTRY_COMMIT=registry.REGISTRY_COMMIT
base.r2.r.REGISTRY_COMMIT=registry.REGISTRY_COMMIT
NEED=base.NEED
PAIR=("ARTMANI_LAYOUT","ARTMONEY_SURVIVE")
PRIOR=(
    ("49929910050",Path("runtime/hash-crystal-r3-prior/r2b")),
    ("49931956119",Path("runtime/hash-crystal-r3-prior/r2c")),
)
ROLES=("fresh","replay_fit","protected_held","semantic_held")
SHRINK=.72
EXPAND=1.08
MIN_FACTOR=.25
MAX_FACTOR=1.5

original_protocol=base.protocol
def protocol():
    q=original_protocol()
    NEED(q["design"]["paired_arms"]==list(PAIR)
         and q["design"]["adaptive_policy"]=={"base_lr":base.LR,"initial_factor":1,
             "shrink_on_own_fit_rejection":SHRINK,"expand_on_joint_commit":EXPAND,
             "hold_on_other_arm_rejection":1,"min_factor":MIN_FACTOR,"max_factor":MAX_FACTOR,
             "threshold_adaptive_vs_layout":base.RISK,"heldout_feedback":False}
         and q["design"]["fit_risk"]==base.FIT_RISK
         and q["design"]["retention_risk_each_group"]==base.RISK
         and q["replication_of_run"]==[int(run) for run,_ in PRIOR]
         and q["limits"]["production_authority"] is False,"ARTMONEY_R3_PROTOCOL")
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
        evidence.append((plan,event))
    return evidence

def exclusions():
    return {row["sha256"] for plan,_ in previous() for role in ROLES for row in plan["split"][role]}

def fresh_plan(rows,documents,r1_exam):
    excluded=exclusions()
    result=r2c.original_plan_next({h:r for h,r in rows.items() if h not in excluded},documents,r1_exam)
    NEED(all(r["sha256"] not in excluded for group in result for r in group),"REUSED_SOURCE")
    return result

registry.plan_next=fresh_plan
base.r2.plan_next=fresh_plan

def distinct_capture():
    event=r2c.old_capture()
    if event["source_hash"] in {e["source_hash"] for _,e in previous()}:
        raise ValueError("DUPLICATE_EVENT")
    return event
prior.capture=distinct_capture

# Both paired arms use exactly R2C's ARTMANI_LAYOUT seed, not arm-separated seeds.
def paired_seed(arm,event,name,tensor):
    return r2c.layout_seed(PAIR[0] if arm in PAIR else arm,event,name,tensor)
base.seed_tensor=paired_seed

def digest_state(obj):
    tree,raw=base.p.pack(obj)
    return base.p.digest(base.p.canonical({"tree":tree,"tensor_bytes":base.p.digest(raw)}))

def initial_match(children,opts,migration):
    signatures={a:{"model":digest_state(dict(children[a].state_dict())),
                   "optimizer":digest_state(opts[a].state_dict()),
                   "new_rows":base.p.digest(base.p.canonical(migration[a]["initialized"]))}
                for a in base.ARMS}
    left,right=(signatures[a] for a in PAIR)
    NEED(left==right,"PAIRED_INIT_DIGEST")
    NEED(all(torch.equal(v,children[PAIR[1]].state_dict()[k])
             for k,v in children[PAIR[0]].state_dict().items()),"PAIRED_MODEL_EXACT")
    NEED(len({s["model"] for s in signatures.values()})==len(base.ARMS)-1,"ONLY_DECLARED_PAIR_IDENTICAL")
    receipt={"pair":list(PAIR),"exact_model_and_adamw":True,"signatures":signatures,
             "initial_lr":base.LR,"shared_proposal_rng":True}
    print("ARTMONEY_R3_PAIRED_INITIALIZATION",json.dumps(receipt,sort_keys=True),flush=True)
    return receipt
base.initial_match=initial_match

def proposed_lr(arm,i,hist,exposure):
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
    NEED(not ({r["sha256"] for role in ROLES for r in q["split"][role]} & excluded),"REPEATED_DOCUMENT_EXAM")
    cfg={**parent.config.to_dict(),"context_length":256,"ff_mult":5}
    probe=base.r2.at(fit[0],0,parent.config.context_length)[0]
    children={};opts={};migration={}
    for arm in base.ARMS:
        children[arm],opts[arm],migration[arm]=base.init_arm(arm,event,parent,old_opt,probe,cfg)
    recreated=initial_match(children,opts,migration)
    NEED(recreated==result["initialization_receipt"],"INDEPENDENT_INITIALIZATION_REPLAY")
    histories={a:result["arms"][a]["fit_history"] for a in base.ARMS}
    accepted=result["accepted_updates_per_arm"]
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
    # At the first proposal both paired arms have the same starting state, RNG and rate.
    first_left,first_right=(histories[a][0] for a in PAIR)
    NEED(first_left["fit_accepted"]==first_right["fit_accepted"]
         and first_left["loss"]==first_right["loss"]
         and first_left["fit"]==first_right["fit"],"FIRST_PAIRED_STEP_NOT_IDENTICAL")
    return {"initialization_recreated":True,"policy_schedule_replayed":True,
            "first_proposal_identical":True,"continuity_states_checked":len(base.ARMS) if accepted else 0,
            "distinct_prior_runs":[run for run,_ in PRIOR],
            "learning_rates":{a:[z["lr"] for z in histories[a]] for a in PAIR}}
base.independent_initial_check=independent_initial_check

def comparison(result,outcomes,initial_check):
    control,adaptive=(outcomes[a] for a in PAIR)
    delta=adaptive["semantic_nll_gain"]-control["semantic_nll_gain"]
    # Effect size threshold frozen before pool connection; no automatic promotion.
    limit=base.RISK
    both_retain=control["retention_pass"] and adaptive["retention_pass"]
    schedule_differed=initial_check["learning_rates"][PAIR[0]]!=initial_check["learning_rates"][PAIR[1]]
    return {**initial_check,"semantic_gain_delta_adaptive_minus_layout":delta,
            "anchor_regression_delta_adaptive_minus_layout":adaptive["anchor_regression"]-control["anchor_regression"],
            "both_retention_pass":both_retain,"free_exact_delta":adaptive["free_exact"]-control["free_exact"],
            "schedule_differed":schedule_differed,"predeclared_effect_threshold":limit,
            "single_event_positive_screen":bool(result["accepted_updates_per_arm"] and schedule_differed
                and both_retain and delta>=limit and adaptive["functional_acquisition_pass"]),
            "replication_required":True,"production_authority":False}
base.independent_comparison=comparison

def exam():
    base.exam()
    result=base.sealed(base.OUT/"exam.json")
    if "paired_comparison" in result:
        print("ARTMONEY_R3_PAIRED_EXAM",json.dumps(result["paired_comparison"],sort_keys=True),flush=True)

if __name__=="__main__":
    {"freeze":base.freeze,"observe":prior.observe,"train":base.train,"exam":exam}[sys.argv[1]]()
