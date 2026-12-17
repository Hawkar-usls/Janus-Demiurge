"""R3F: three additional matched neural arms on the live R3D transactional trainer.
Research-only. R3D provenance, G66 custody, hard selection, rollback and
independent exam remain authoritative. No automatic production promotion.
"""
import json
import math
import os
import sys
from pathlib import Path
import torch
from tools import janus_hash_crystal_artmoney_r3d_real as r3d
from tools import janus_hash_crystal_r3f_rejection_policy as chaos
from tools.janus_hash_crystal_r3e_preflight import verify as preflight

base=r3d.base
NEED=base.NEED
EXTRA=chaos.ARMS
R3D_ARMS=tuple(base.ARMS)
base.ARMS=R3D_ARMS+EXTRA
base.OUT=Path("runtime/hash-crystal-artmoney-r3f")
R3F=Path("protocol/JANUS_HASH_CRYSTAL_ARTMONEY_R3F_REJECTION_AWARE.json")

def frozen():
    preflight()
    q=json.loads(R3F.read_text())
    NEED(q["status"]=="FROZEN_RESEARCH_ONLY" and not q["production_authority"],"R3F_AUTHORITY")
    return q

# R3D's sealed scientific protocol remains the authority for its ten original arms.
# Temporarily restore that exact arm inventory only while validating its frozen
# protocol; R3F arms are separately bound by the immutable R3F contract.
original_r3d_protocol=r3d.protocol
def inherited_protocol():
    expanded=base.ARMS
    NEED(tuple(expanded)==R3D_ARMS+EXTRA,"R3F_ARM_INVENTORY")
    try:
        base.ARMS=R3D_ARMS
        return original_r3d_protocol()
    finally:
        base.ARMS=expanded
r3d.protocol=inherited_protocol
base.protocol=inherited_protocol

old_seed=base.seed_tensor
def seed_tensor(arm,event,name,tensor):
    return old_seed(r3d.PAIR[0] if arm in EXTRA else arm,event,name,tensor)
base.seed_tensor=seed_tensor

def initial_match(children,opts,migration):
    signatures={a:{"model":r3d.digest_state(dict(children[a].state_dict())),
                   "optimizer":r3d.digest_state(opts[a].state_dict()),
                   "new_rows":base.p.digest(base.p.canonical(migration[a]["initialized"]))}
                for a in base.ARMS}
    group=r3d.MATCHED+EXTRA
    NEED(all(signatures[a]==signatures[group[0]] for a in group),"R3F_INITIAL_INHERITANCE")
    NEED(len({s["model"] for s in signatures.values()})==len(base.ARMS)-len(group)+1,"R3F_UNDECLARED_DUPLICATE")
    receipt={"matched_group":list(group),"exact_model_and_adamw":True,"signatures":signatures,
             "optimizer_lr_before_policy":base.LR,
             "first_proposal_lr":{a:proposed_lr(a,1,{},[]) for a in group},
             "shared_proposal_rng":True}
    NEED(all(math.isclose(receipt["first_proposal_lr"][a],base.LR) for a in EXTRA),"R3F_FIRST_RATE")
    print("R3F_MATCHED_INITIALIZATION",json.dumps(receipt,sort_keys=True),flush=True)
    return receipt
r3d.initial_match=initial_match
base.initial_match=initial_match

old_lr=r3d.proposed_lr
def training_history(hist,exposure,arm,i):
    # Reconstruct solely from immutable prior training-fit receipts.
    rows=[]
    best=None
    for z,tx in zip(hist.get(arm,[])[:i-1],exposure[:i-1]):
        fit=z["fit"]["fit"]
        NEED(len(fit)>0 and all(math.isfinite(v) for v in fit),"R3F_FIT_FINITE")
        score=sum(fit)/len(fit)
        rows.append({"joint_committed":bool(tx["joint_accepted"]),"fit_score":score})
    return rows

def proposed_lr(arm,i,hist,exposure):
    if arm not in EXTRA:
        return old_lr(arm,i,hist,exposure)
    if i==1:
        return base.LR
    rows=training_history(hist,exposure,arm,i)
    schedule=chaos.decision(rows,arm)
    factor=schedule["factor"]
    NEED(.75<=factor<=1.25,"R3F_CHAOS_RATE_BOUND")
    return base.LR*factor
r3d.proposed_lr=proposed_lr
base.proposed_lr=proposed_lr

original_freeze=r3d.freeze
def freeze():
    frozen()
    original_freeze()
    # Immutable pre-observation artifact binding, written separately.
    base.save(base.OUT/"r3f-contract.json",{"schema":"janus.r3f.frozen_binding.v1",
              "r3f_protocol_sha256":base.c.filehash(R3F),
              "r3d_plan_sha256":base.sealed(base.OUT/"plan.json")["sha256"],
              "arms":list(base.ARMS),"production_authority":False})
    print("R3F_FROZEN_BINDING",base.sealed(base.OUT/"r3f-contract.json")["sha256"],flush=True)

old_validate=base.validate_plan
def validate_plan():
    frozen()
    q=old_validate()
    binding=base.sealed(base.OUT/"r3f-contract.json")
    NEED(binding["r3f_protocol_sha256"]==base.c.filehash(R3F)
         and binding["r3d_plan_sha256"]==q["sha256"]
         and binding["arms"]==list(base.ARMS)
         and binding["production_authority"] is False,"R3F_FROZEN_BIND")
    return q
base.validate_plan=validate_plan

old_comparison=base.independent_comparison
def independent_comparison(result,outcomes,initial):
    prior=old_comparison(result,outcomes,initial)
    controls={a:outcomes[a] for a in EXTRA}
    NEED(all(result["arms"][a]["accepted"]==result["accepted_updates_per_arm"] for a in EXTRA),"R3F_EQUAL_ADAMW")
    hist={a:result["arms"][a]["fit_history"] for a in EXTRA}
    trigger_receipts={}
    for a in EXTRA:
        trigger_receipts[a]=chaos.decision(training_history(hist,result["exposure"],a,len(hist[a])+1),a)
        for i,z in enumerate(hist[a],1):
            expected=proposed_lr(a,i,hist,result["exposure"])
            NEED(math.isclose(z["lr"],expected,rel_tol=1e-14,abs_tol=0),"R3F_INDEPENDENT_SCHEDULE")
    return {**prior,"r3f":{"arms":{a:{"retention_pass":v["retention_pass"],
                   "functional_acquisition_pass":v["functional_acquisition_pass"],
                   "free_exact":v["free_exact"],"semantic_nll_gain":v["semantic_nll_gain"]} for a,v in controls.items()},
                   "equal_adamw_updates":True,"independent_schedule_replayed":True,"trigger_receipts":trigger_receipts,
                   "production_authority":False,"formal_maat_five_axis_pass":False}}
base.independent_comparison=independent_comparison

def exam():
    base.exam()
    result=base.sealed(base.OUT/"exam.json")
    if "paired_comparison" in result:
        print("R3F_INDEPENDENT_NEURAL_EXAM",json.dumps(result["paired_comparison"]["r3f"],sort_keys=True),flush=True)

if __name__=="__main__":
    {"freeze":freeze,"observe":r3d.prior.observe,"train":base.train,"exam":exam}[sys.argv[1]]()
