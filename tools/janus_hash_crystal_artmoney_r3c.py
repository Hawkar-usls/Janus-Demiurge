"""R3C: Odonto-inspired hard-experience growth and bounded recovery. Research only.
Reuse the matched neural trainer, authentic pool event, and frozen rate controls.
SAT donor is not used as a neural optimizer; lifecycle operator is adapted.
"""
import json, math, os, sys
from pathlib import Path
import torch
from tools import janus_hash_crystal_fresh_r2c as r2c

base=r2c.base
prior=r2c.prior
registry=r2c.registry
base.OUT=Path("runtime/hash-crystal-artmoney-r3c")
base.PROTOCOL=Path("protocol/JANUS_HASH_CRYSTAL_ARTMONEY_R3C.json")
registry.REGISTRY_COMMIT="775f8e636418af1cf0715570ed079b63e4c43ce8"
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
    ("49929910050",Path("runtime/hash-crystal-r3c-prior/r2b")),
    ("49931956119",Path("runtime/hash-crystal-r3c-prior/r2c")),
    ("49994554517",Path("runtime/hash-crystal-r3c-prior/r3")),
    ("50001190205",Path("runtime/hash-crystal-r3c-prior/r3b")),
)
ROLES=("fresh","replay_fit","protected_held","semantic_held")
SHRINK=.72
EXPAND=1.08
MIN_FACTOR=.25
MAX_FACTOR=1.5
POOL_CAP=64
MIN_POOL=32
MAX_PROPOSALS=2*base.STEPS
HARD_CONTRACT={"pool_cap":POOL_CAP,"minimum_pool":MIN_POOL,"ranking":"most_negative_cosine_of_fresh_gradient_against_real_replay_refs_then_semantic_nll_then_sha256",
               "parent_context_only":True,"heldout_scoring":False,"max_retries_per_row":1,"max_proposals":MAX_PROPOSALS,
               "retry_same_batch_and_rng":True,"synthetic_rows":False,"fit_gate_unchanged":True}

original_protocol=base.protocol
def protocol():
    q=original_protocol()
    NEED(q["design"]["paired_arms"]==list(MATCHED)
         and q["design"]["rate_controls"]=={"fixed_high":FIXED_LR,"open_loop":list(OPEN_LOOP),
             "fixed_basis":"arithmetic_mean_of_R3_open_loop_proposal_rates", "heldout_feedback":False}
         and math.isclose(FIXED_LR,sum(OPEN_LOOP)/len(OPEN_LOOP),rel_tol=1e-14)
         and len(OPEN_LOOP)==base.STEPS
         and q["design"]["hard_experience"]==HARD_CONTRACT
         and q["design"]["adaptive_policy"]=={"base_lr":base.LR,"initial_factor":1,
             "shrink_on_own_fit_rejection":SHRINK,"expand_on_joint_commit":EXPAND,
             "hold_on_other_arm_rejection":1,"min_factor":MIN_FACTOR,"max_factor":MAX_FACTOR,
             "threshold_adaptive_vs_layout":base.RISK,"heldout_feedback":False}
         and q["design"]["fit_risk"]==base.FIT_RISK
         and q["design"]["retention_risk_each_group"]==base.RISK
         and q["replication_of_run"]==[int(run) for run,_ in PRIOR]
         and q["limits"]["production_authority"] is False,"ARTMONEY_R3C_PROTOCOL")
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
        if run=="50001190205":
            exam=base.sealed(root/"exam.json")
            result=base.sealed(root/"result.json")
            NEED(exam["result"]==result["sha256"] and result["plan"]==plan["sha256"]
                 and result["event"]==event["sha256"] and exam["authority"] is False
                 and exam["paired_comparison"]["adaptive_equals_open_loop_schedule"] is True,
                 "R3B_CONTROL_EVIDENCE_BIND")
        evidence.append((plan,event))
    return evidence

def exclusions():
    return {row["sha256"] for plan,_ in previous() for role in ROLES for row in plan["split"][role]}

def excluded_paths():
    return {row["path"] for plan,_ in previous() for role in ROLES for row in plan["split"][role]}

def research_record(path):
    p=path.casefold()
    return any(s in p for s in ("artmoney","artmani","hash-crystal","hash_crystal"))

def eligible_inventory(rows):
    excluded=exclusions();prior_paths=excluded_paths()
    return {h:r for h,r in rows.items() if h not in excluded
            and r["path"] not in prior_paths and not research_record(r["path"])}

def hard_selection(parent,rows,documents,r1_exam):
    # Reserve replay and held-out rows by existing hash-split rule; never score held-out.
    rows=eligible_inventory(rows)
    _,fit,held,facts=r2c.original_plan_next(rows,documents,r1_exam)
    offered={z["sha256"] for z in base.read(Path("janus_model/state/LAST_CORPUS_MANIFEST.json"))["records"] if z["split"]=="train"}
    ctx=parent.config.context_length
    pool=[r for h,r in sorted(rows.items()) if h not in documents and h not in r1_exam and h not in offered
          and int(h[:8],16)%10!=0 and r["fact"] and len(b"".join(r["fact"]))-1<=ctx][:POOL_CAP]
    NEED(len(pool)>=MIN_POOL,"HARD_REAL_POOL_INSUFFICIENT")
    before=digest_state(dict(parent.state_dict()))
    parent.eval()
    named=list(parent.named_parameters())
    refs=base.r3.replay_refs(parent,[base.r2.at(r,0,ctx) for r in fit])
    matrix=torch.stack([torch.cat([ref[k].reshape(-1) for k,_ in named]) for ref in refs])
    norms=matrix.norm(dim=1)
    NEED(bool(torch.isfinite(matrix).all()) and bool((norms>0).all()),"HARD_REPLAY_GRADIENT")
    matrix=matrix/norms[:,None]
    ranked=[]
    for row in pool:
        x,y,_=base.r2.at(row,0,ctx);sx,sy,_=base.r1.fact_pair(row)
        _,raw=parent(x,y);_,sem=parent(sx,sy)
        grads=torch.autograd.grad(.45*raw+.20*sem,[v for _,v in named])
        vec=torch.cat([g.detach().reshape(-1) for g in grads])
        norm=vec.norm()
        NEED(bool(torch.isfinite(vec).all()) and float(norm)>0,"HARD_GRADIENT")
        # A negative dot is a first-order interference proxy, not an observed rejection.
        cos=float((matrix@(vec/norm)).min())
        vals=(cos,float(raw.detach()),float(sem.detach()))
        NEED(all(math.isfinite(v) for v in vals),"HARD_SCORE_FINITE")
        ranked.append({"sha256":row["sha256"],"path":row["path"],"min_cosine":round(cos,7),
                       "raw_nll":round(vals[1],7),"semantic_nll":round(vals[2],7)})
    ranked.sort(key=lambda z:(z["min_cosine"],-z["semantic_nll"],z["sha256"]))
    chosen=[rows[z["sha256"]] for z in ranked[:base.STEPS]]
    NEED(before==digest_state(dict(parent.state_dict())),"PULP_PARENT_CHANGED_BY_SCORER")
    NEED(not ({r["sha256"] for r in chosen+fit}&{r["sha256"] for r in held+facts}),"HARD_SPLIT_LEAK")
    receipt={"schema":"janus.odonto.hard_fit_rank.r1","authority":False,"parent":base.r2.PARENT,
             "registry_commit":registry.REGISTRY_COMMIT,"parent_context":ctx,
             "scoring_contract":HARD_CONTRACT,"ranked":ranked,
             "selected":[z["sha256"] for z in ranked[:base.STEPS]],
             "negative_cosine_count":sum(z["min_cosine"]<0 for z in ranked)}
    return (chosen,fit,held,facts),receipt

def freeze():
    base.scope();v=protocol();ledger=base.sealed(base.LEDGER)
    NEED(ledger["production_authority"] is False,"LEDGER_SCOPE")
    rows,_=base.r2.inventory()
    parent,_,_=base.recover_parent()
    groups,receipt=hard_selection(parent,dict(sorted(rows.items())),ledger["documents"],set())
    base.save(base.OUT/"difficulty.json",receipt)
    rd=base.sealed(base.OUT/"difficulty.json")
    split=base.r2.source_plan(*groups)
    base.save(base.OUT/"plan.json",{"schema":"janus.hash.crystal.odonto.r3c.plan","protocol_sha256":base.c.filehash(base.PROTOCOL),
        "parent":base.r2.PARENT,"prior_ledger":ledger["sha256"],"split":split,"architecture":v["architecture"],
        "design":v["design"],"source":v["source"],"initialization":v["initialization"],"difficulty_sha256":rd["sha256"],
        "run":os.environ["GITHUB_RUN_ID"],"code":os.environ["GITHUB_SHA"],"authority":False})
    print("HASH_CRYSTAL_PLAN_FROZEN",base.sealed(base.OUT/"plan.json")["sha256"],flush=True)
    print("ODONTO_HARD_SELECTION",json.dumps({"pool_scored":len(receipt["ranked"]),
           "negative_cosine_count":receipt["negative_cosine_count"],"selected":receipt["ranked"][:base.STEPS],
           "receipt_sha256":rd["sha256"]},sort_keys=True),flush=True)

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
    print("ARTMONEY_R3C_MATCHED_INITIALIZATION",json.dumps(receipt,sort_keys=True),flush=True)
    return receipt
base.initial_match=initial_match

def proposed_lr(arm,i,hist,exposure):
    if arm==FIXED:
        return FIXED_LR
    if arm==RAMP:
        return OPEN_LOOP[min(i,len(OPEN_LOOP))-1]
    if arm!=PAIR[1] or i==1:
        return base.LR
    previous_step=hist[arm][i-2]
    previous_joint=exposure[i-2]["joint_accepted"]
    # Only own previous fit assessment and actual joint commit are input.
    factor=SHRINK if not previous_step["fit_accepted"] else EXPAND if previous_joint else 1.0
    return min(base.LR*MAX_FACTOR,max(base.LR*MIN_FACTOR,previous_step["lr"]*factor))
base.proposed_lr=proposed_lr

# Odonto lifecycle: immutable PULP, transient branch, DENTIN commit or EXIT rollback.
def proposal_rows(fresh,exposure):
    for row in fresh:
        yield row
        if not exposure[-1]["joint_accepted"]:
            yield row
base.proposal_rows=proposal_rows
base.proposal_limit=lambda:MAX_PROPOSALS

def proposal_slot(i,row,exposure):
    if not exposure:
        return 1
    last=exposure[-1]
    return last["odonto"]["slot"] if last["fresh"]["source_sha256"]==row["sha256"] else last["odonto"]["slot"]+1
base.proposal_slot=proposal_slot

def pulp_digest(q,event):
    return base.SHA(base.p.canonical({"parent":base.r2.PARENT,"plan":q["sha256"],"event":event["sha256"]}))

def state_sig(model,optimizer):
    return {"model":digest_state(dict(model)),"optimizer":digest_state(optimizer)}

def tubule_digest(pulp,arm,i,slot,bh,before,previous):
    return base.SHA(base.p.canonical({"pulp":pulp,"arm":arm,"proposal":i,"slot":slot,"batch":bh,
                                      "before":before,"previous_tubule":previous}))

def transaction_metadata(q,event,i,slot,row,bh,snapshots,children,opts,results,joint,exposure):
    pulp=pulp_digest(q,event);last=exposure[-1]["odonto"] if exposure else None
    retry=bool(last and last["slot"]==slot)
    branches={}
    for arm in base.ARMS:
        prior=last["branches"][arm] if last else None
        before=state_sig(*snapshots[arm])
        after=state_sig(children[arm].state_dict(),opts[arm].state_dict())
        NEED(prior is None or before==prior["after"],"ODONTO_LINEAGE")
        NEED(joint or before==after,"ODONTO_ROLLBACK_NOT_EXACT")
        if joint:
            NEED(before["model"]!=after["model"],"ODONTO_NO_GROWTH")
        branches[arm]={"tubule":tubule_digest(pulp,arm,i,slot,bh,before,prior["tubule"] if prior else None),
            "previous_tubule":prior["tubule"] if prior else None,"before":before,"after":after,
            "vitality":bool(results[arm]["accepted"]),
            "exit":"DENTIN_COMMITTED" if joint else "CONFLICT_ROLLBACK" if not results[arm]["accepted"] else "PEER_ROLLBACK",
            "regenerated_from":prior["tubule"] if retry else None}
    return {"odonto":{"pulp":pulp,"slot":slot,"attempt":2 if retry else 1,"branches":branches}}
base.transaction_metadata=transaction_metadata

def validate_exposure(exposure):
    NEED(base.STEPS<=len(exposure)<=MAX_PROPOSALS,"ODONTO_PROPOSAL_BUDGET")
    j=0;last=None
    for slot in range(1,base.STEPS+1):
        NEED(j<len(exposure),"ODONTO_SLOT_MISSING")
        first=exposure[j];NEED(first["odonto"]["slot"]==slot and first["odonto"]["attempt"]==1,"ODONTO_SLOT_ORDER")
        j+=1
        if not first["joint_accepted"]:
            NEED(j<len(exposure),"ODONTO_RETRY_MISSING")
            retry=exposure[j]
            NEED(retry["odonto"]["slot"]==slot and retry["odonto"]["attempt"]==2
                 and retry["batch_sha256"]==first["batch_sha256"]
                 and retry["fresh"]==first["fresh"] and retry["replay"]==first["replay"]
                 and retry["semantic"]==first["semantic"],"ODONTO_RETRY_BATCH_BIND")
            j+=1
    NEED(j==len(exposure),"ODONTO_EXTRA_PROPOSALS")
    for i,entry in enumerate(exposure,1):
        o=entry["odonto"];NEED(entry["proposal"]==i and set(o["branches"])==set(base.ARMS)
            and entry["joint_accepted"]==all(entry["individual_fit"].values()),"ODONTO_EXPOSURE_BIND")
        for arm,b in o["branches"].items():
            prev=last["branches"][arm] if last else None
            prev_id=prev["tubule"] if prev else None
            NEED(b["previous_tubule"]==prev_id and (prev is None or b["before"]==prev["after"])
                 and b["tubule"]==tubule_digest(o["pulp"],arm,i,o["slot"],entry["batch_sha256"],b["before"],prev_id)
                 and b["vitality"]==entry["individual_fit"][arm]
                 and b["exit"]==("DENTIN_COMMITTED" if entry["joint_accepted"] else "CONFLICT_ROLLBACK" if not b["vitality"] else "PEER_ROLLBACK")
                 and b["regenerated_from"]==(prev_id if o["attempt"]==2 else None)
                 and (entry["joint_accepted"] or b["before"]==b["after"]),"ODONTO_TUBULE_WITNESS")
        last=o
base.validate_exposure=validate_exposure

def independent_initial_check(q,event,result,parent,old_opt,g,fit):
    # Independent recreation from original G66, recorded event, and frozen plan.
    NEED(event["source_hash"] not in {e["source_hash"] for _,e in previous()},"REPEATED_EVENT_EXAM")
    excluded=exclusions()
    prior_paths=excluded_paths()
    NEED(all(r["sha256"] not in excluded and r["path"] not in prior_paths
             and not research_record(r["path"]) for role in ROLES for r in q["split"][role]),"REPEATED_DOCUMENT_EXAM")
    # Re-score only the same training-only pool, using original parent. No held-out loss queried.
    rd=base.sealed(base.OUT/"difficulty.json")
    NEED(rd["sha256"]==q["difficulty_sha256"] and rd["authority"] is False,"ODONTO_DIFFICULTY_BIND")
    ledger=base.sealed(base.LEDGER)
    NEED(ledger["sha256"]==q["prior_ledger"],"ODONTO_LEDGER_BIND")
    rows,_=base.r2.inventory()
    groups,replayed=hard_selection(parent,dict(sorted(rows.items())),ledger["documents"],set())
    NEED(base.r2.source_plan(*groups)==q["split"] and rd["selected"]==replayed["selected"]
         and len(rd["ranked"])==len(replayed["ranked"]),"ODONTO_DIFFICULTY_REPLAY")
    old_scores={r["sha256"]:r for r in rd["ranked"]}
    NEED(set(old_scores)=={r["sha256"] for r in replayed["ranked"]},"ODONTO_DIFFICULTY_POOL")
    for r in replayed["ranked"]:
        old=old_scores[r["sha256"]]
        NEED(old["path"]==r["path"] and all(math.isclose(old[k],r[k],rel_tol=1e-5,abs_tol=1e-6)
             for k in ("min_cosine","raw_nll","semantic_nll")),"ODONTO_DIFFICULTY_DRIFT")
    for z in result["exposure"]:
        NEED(z["odonto"]["pulp"]==pulp_digest(q,event)
             and z["fresh"]["source_sha256"]==rd["selected"][z["odonto"]["slot"]-1],"ODONTO_PULP_BIND")
    cfg={**parent.config.to_dict(),"context_length":256,"ff_mult":5}
    probe=base.r2.at(fit[0],0,parent.config.context_length)[0]
    children={};opts={};migration={}
    for arm in base.ARMS:
        children[arm],opts[arm],migration[arm]=base.init_arm(arm,event,parent,old_opt,probe,cfg)
    recreated=initial_match(children,opts,migration)
    NEED(recreated==result["initialization_receipt"],"INDEPENDENT_INITIALIZATION_REPLAY")
    histories={a:result["arms"][a]["fit_history"] for a in base.ARMS}
    for a in base.ARMS:
        sig=recreated["signatures"][a]
        NEED(result["exposure"][0]["odonto"]["branches"][a]["before"]=={"model":sig["model"],"optimizer":sig["optimizer"]},"ODONTO_INITIAL_DENTIN_BIND")
    accepted=result["accepted_updates_per_arm"]
    final_digests={}
    for arm in base.ARMS:
        NEED(len(histories[arm])==len(result["exposure"]),"LR_HISTORY_LENGTH")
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
            final_digests[arm]=state_sig(state["model"],state["optimizer"])
            NEED(final_digests[arm]==result["exposure"][-1]["odonto"]["branches"][arm]["after"],"ODONTO_FINAL_DENTIN_BIND")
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
    own_rejections=sum(not z["fit_accepted"] for z in histories[PAIR[1]])
    shrink_reactions=sum(histories[PAIR[1]][i-1]["fit_accepted"] is False and histories[PAIR[1]][i]["lr"]<histories[PAIR[1]][i-1]["lr"] for i in range(1,len(histories[PAIR[1]])))
    retries=[z for z in result["exposure"] if z["odonto"]["attempt"]==2]
    return {"initialization_recreated":True,"policy_schedule_replayed":True,
            "hard_pool_scored":len(rd["ranked"]),"hard_pool_negative_cosine_count":rd["negative_cosine_count"],
            "hard_selection_independently_replayed":True,"odonto_lineage_verified":True,
            "joint_rejections":sum(not z["joint_accepted"] for z in result["exposure"]),
            "same_batch_retries":len(retries),"recovered_rows":sum(z["joint_accepted"] for z in retries),
            "adaptive_own_fit_rejections":own_rejections,"adaptive_shrink_reactions":shrink_reactions,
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
    shrink_exercised=initial_check["adaptive_shrink_reactions"]>0
    threshold=base.RISK
    # Identical open-loop execution is not evidence of the value of feedback.
    return {**initial_check,"semantic_gain_delta_adaptive_minus":deltas,
            "anchor_regression_delta_adaptive_minus":anchor_deltas,
            "all_matched_retention_pass":retain,"predeclared_effect_threshold":threshold,
            "adaptive_distinct_from_open_loop":differed,"shrink_exercised":shrink_exercised,
            "odonto_terminal":"RESEARCH_DENTIN__FORMAL_MAAT_AND_CUSTODY_HOLD",
            "nll_effect_screen":bool(result["accepted_updates_per_arm"] and differed and shrink_exercised and retain
                and all(delta>=threshold for delta in deltas.values())),
            "single_event_positive_screen":bool(result["accepted_updates_per_arm"] and differed and shrink_exercised and retain
                and all(delta>=threshold for delta in deltas.values())
                and adaptive["functional_acquisition_pass"]),
            "replication_required":True,"production_authority":False}
base.independent_comparison=comparison

def exam():
    base.exam()
    result=base.sealed(base.OUT/"exam.json")
    if "paired_comparison" in result:
        print("ARTMONEY_R3C_MATCHED_EXAM",json.dumps(result["paired_comparison"],sort_keys=True),flush=True)

if __name__=="__main__":
    {"freeze":freeze,"observe":prior.observe,"train":base.train,"exam":exam}[sys.argv[1]]()
