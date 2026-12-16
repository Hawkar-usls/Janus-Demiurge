"""R3 matched registry learning: same real sources, two bounded capacity arms.

Use verified G66 custody, ARCUS proportional planning, original SURVIVE replay
conflict governor, actual transactional AdamW rollback, and a fresh heldout
exam. Local research only; never mutate production or the G67 candidate.
"""
from __future__ import annotations
import json
import os
import random
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from tools import registry_assimilation_r1 as r1, registry_assimilation_continuation_r2 as r2
from tools import registry_proportional_growth_r3 as growth
from tools import native_causal_gradient_r60 as gradient
from tools.survive_pareto_r6c import protect_replay_conflicts
from tools.native_selective_plasticity_r65g import actual_step_transaction
from tools.conductor_live_experience_train_r1 import elastic_parent
from janus_model import train_registry as n
from janus_model.model import JanusTinyTransformer,parameter_count
from janus_model.extensions import native_portable as p,native_continuity as c,generation67_proof as g67

STATE=Path("demiurge/conductor/state/REGISTRY_ASSIMILATION_R3")
OUT=Path("runtime/registry-assimilation-r3")
LR=1.5e-6
FIT_RISK=.0001
RISK=.0005
STEPS=8
SEED=671318
need=r1.need
write=r1.write
sha=r1.sha


@torch.no_grad()
def migrate(parent,old_opt,probe,config):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        expanded,arcus=elastic_parent(parent,probe,config["context_length"])
        child=JanusTinyTransformer(replace(expanded.config,ff_mult=config["ff_mult"]))
        original=expanded.state_dict()
        sd=child.state_dict()
        for name,v in original.items():
            dst=sd[name]
            if dst.shape==v.shape:
                dst.copy_(v)
            elif name.endswith("linear1.weight") or name.endswith("linear1.bias"):
                dst[:v.shape[0]].copy_(v)
            elif name.endswith("linear2.weight"):
                dst.zero_()
                dst[:,:v.shape[1]].copy_(v)
            else:
                raise ValueError("R3_UNKNOWN_GROWTH:"+name)
        child.load_state_dict(sd,strict=True)
    for name,v in parent.state_dict().items():
        need(torch.equal(v,child.state_dict()[name][tuple(slice(0,k) for k in v.shape)]),"R3_PREFIX:"+name)
    need(child.token.weight is child.lm_head.weight,"R3_WEIGHT_TIE")
    child.eval();parent.eval()
    a,_=parent(probe);b,_=child(probe)
    need(torch.allclose(a,b,rtol=1e-5,atol=1e-5),"R3_PREFIX_LOGITS")
    opt=torch.optim.AdamW(child.parameters(),lr=LR,weight_decay=.01)
    named=dict(parent.named_parameters())
    for name,param in child.named_parameters():
        prior=named[name];old=old_opt.state[prior]
        dst={"step":old["step"].clone()}
        for k in ("exp_avg","exp_avg_sq"):
            x=torch.zeros_like(param)
            slices=tuple(slice(0,q) for q in prior.shape)
            x[slices].copy_(old[k])
            need(torch.equal(x[slices],old[k]),"R3_MOMENT_PREFIX")
            dst[k]=x
        opt.state[param]=dst
    return child,opt,{"parameters":parameter_count(child),"configuration":child.config.to_dict(),
        "exact_inherited_tensor_slices":True,"adamw_moments_prefix_exact":True,
        "prefix_logit_max_abs_delta":float((a-b).abs().max()),"arcus":arcus}


def replay_refs(model,batches):
    model.eval()
    named=list(model.named_parameters())
    refs=[]
    for x,y,_ in batches:
        _,loss=model(x,y)
        values=torch.autograd.grad(loss,[v for _,v in named])
        refs.append({name:g.detach().clone() for (name,_),g in zip(named,values)})
    return refs


def run_arm(name,config,expected,parent,old_opt,g,initial_rng,fit,held,facts,fresh,anchor,baseline,plan):
    random.setstate(initial_rng[0]);torch.set_rng_state(initial_rng[1]);g.set_state(initial_rng[2])
    old=parent.config.context_length
    child,opt,mig=migrate(parent,old_opt,fit[0][0],config)
    need(mig["parameters"]==expected,"R3_PLANNER_PARAMETER_PARITY")
    target=child.config.context_length
    fit0=r2.losses(child,fit);fitprev=fit0
    trace=[];exposure=[]
    for i,row in enumerate(fresh,1):
        x,y,raw=r2.at(row,0,target)
        sx,sy,sem=r1.fact_pair(row)
        rx,ry,replay=fit[(i-1)%len(fit)]
        before=r2.losses(child,[(x,y,raw),(sx,sy,sem)])
        # References are optimization-fit only, never heldout or old R1/R2 exam.
        refs=replay_refs(child,fit)
        bh=sha(p.canonical([c.batch_digest(x,y),c.batch_digest(rx,ry),c.batch_digest(sx,sy)]))
        loss_box={}
        def propose():
            child.train()
            logits,rawloss=child(x,y)
            _,semloss=child(sx,sy)
            with torch.no_grad():
                teacher,_=parent(rx)
            student,replayloss=child(rx,ry)
            kl=F.kl_div(F.log_softmax(student,dim=-1),F.softmax(teacher,dim=-1),reduction="sum")/rx.numel()
            loss=.45*rawloss+.20*semloss+.25*replayloss+.10*kl
            loss_box["value"]=float(n.maat_guarded_step(child,opt,logits,loss,i))
        def measure():
            return {"fit":r2.losses(child,fit),"current":r2.losses(child,[(x,y,raw),(sx,sy,sem)])}
        def accept(m):
            return (all(z<=min(a*(1+FIT_RISK),b*(1+FIT_RISK))
                        for a,b,z in zip(fit0,fitprev,m["fit"]))
                    and sum(m["fit"])<=sum(fitprev)
                    and sum(m["current"])<sum(before))
        result=actual_step_transaction(child,opt,g,propose,
            lambda prior:protect_replay_conflicts(child,prior,refs,gradient),measure,accept)
        ok=result["accepted"]
        if ok:
            fitprev=result["fit"]["fit"]
            trace.append({"step":len(trace)+1,"batch_sha256":bh,"loss_hex":loss_box["value"].hex()})
        exposure.append({"proposal":i,"arm":name,"fresh":raw,"replay":replay,"semantic":sem,
                        "batch_sha256":bh,"accepted_fit_update":ok,"fit":result["fit"],
                        "protection":result["protection"],"current_before":before})
        print("REGISTRY_R3_PROPOSAL",name,i,ok,flush=True)
    end=r1.measure(child,held,facts,anchor)
    regress={k:end["protected_groups"][k]/v-1 for k,v in baseline["protected_groups"].items()}
    ad=end["anchor_nll"]/baseline["anchor_nll"]-1
    sg=1-end["semantic_nll"]/baseline["semantic_nll"]
    retain=all(v<=RISK for v in regress.values()) and ad<=RISK and all(
        not b["exact_teacher_forced"] or a["exact_teacher_forced"]
        for b,a in zip(baseline["semantic_rows"],end["semantic_rows"]))
    accepted=len(trace)
    need(all(v["step"].item()==24+accepted for v in opt.state.values()),"R3_ADAMW_STEP")
    archive=None
    if accepted:
        root=OUT/name
        identity={"parent":r2.PARENT,"registry_commit":r2.REGISTRY_COMMIT,
            "plan":plan["sha256"],"arm":name,"train":sha(p.canonical(exposure)),
            "config":child.config.to_dict(),"steps":accepted,"optimizer_step_offset":24,
            "lr":LR,"runtime":c.fingerprint(),"research_only":True}
        rec=c.save(root/"continuity",identity,child,opt,g,trace)
        n.save_checkpoint(root/"research-candidate.pt",child,{"scope":"REGISTRY_R3_RESEARCH_ONLY",
            "parent_checkpoint_sha256":r2.PARENT,"continuity_sha256":rec["sha256"],"production_authority":False})
        archive={"continuity":rec,"checkpoint_sha256":c.filehash(root/"research-candidate.pt")}
    return {"migration":mig,"proposals":len(exposure),"accepted_fit_updates":accepted,
        "optimizer_step":24+accepted,"retention_local_pass":retain,"semantic_relative_nll_gain":sg,
        "anchor_relative_regression":ad,"protected_relative_regressions":regress,"heldout":end,
        "candidate":archive,"local_dual_pass":bool(accepted and retain and sg>=RISK)},exposure


def run():
    r2.scope()
    need(not (STATE/"result.json").exists(),"R3_ALREADY_RECORDED")
    OUT.mkdir(parents=True,exist_ok=False)
    old_result=r2.read(r2.STATE/"result.json")
    old_ledger=r2.read(r2.STATE/"ledger.json")
    need(p.verify(old_result) and p.verify(old_ledger) and old_result["sha256"]==old_ledger["r2_result"]
        and old_result["parent"]==r2.PARENT and old_result["production_authority"] is False
        and old_ledger["admitted_documents"]==0 and old_ledger["source_commit"]==r2.REGISTRY_COMMIT,
        "R3_PRIOR_LEDGER_BIND")
    rows,paths=r2.inventory()
    docs=old_ledger["documents"]
    fresh,fit,held,facts=r2.plan_next(rows,docs,set())
    split=r2.source_plan(fresh,fit,held,facts)
    parent,old_opt,g=r1.restore_parent(g67.load_protocol())
    initial_rng=(random.getstate(),torch.get_rng_state().clone(),g.get_state().clone())
    old=parent.config.context_length
    prop=growth.propose(parent=parent.config.to_dict(),parent_parameters=parameter_count(parent),
        source_lengths=[len(z["raw"])-1 for z in fresh],
        attention_pairs=old_result["migration"]["new_context"]**2,
        checkpoint_limit=old_result["migration"]["new_context"],
        previously_exercised_parameters=old_result["migration"]["new_parameters"])
    need(prop["status"]=="MATCHED_GROWTH_STUDY_REQUIRED","R3_NO_DISTINCT_GROWTH")
    plan=p.seal({"schema":"janus.registry.assimilation.r3.matched.plan.v1",
        "parent":r2.PARENT,"prior_ledger":old_ledger["sha256"],"previous_result":old_result["sha256"],
        "split":split,"capacity":prop,"proposals_per_arm":STEPS,"fit_risk":FIT_RISK,"risk":RISK,
        "lr":LR,"same_raw_replay_semantic_exposure":True,"authority":False})
    write(STATE/"plan.json",plan)
    fit_batches=[r2.at(z,0,old) for z in fit]
    held_batches=[r2.at(z,0,old) for z in held]
    held_facts=[r1.fact_pair(z) for z in facts]
    ag=torch.Generator().manual_seed(int(g67.load_protocol()["frozen_contracts"].get("anchor_seed",1366)))
    anchor=[n.batch_from(n.tokens(n.DEFAULT_ANCHOR),8,old,ag) for _ in range(24)]
    before=r1.measure(parent,held_batches,held_facts,anchor)
    outcomes={};exposure={}
    for arm in ("context_control","proportional_candidate"):
        spec=prop[arm]
        outcome,events=run_arm(arm,spec["config"],spec["parameters"],parent,old_opt,g,initial_rng,
            fit_batches,held_batches,held_facts,fresh,anchor,before,plan)
        outcomes[arm]=outcome;exposure[arm]=events
        write(OUT/(arm+"-exposure.json"),events)
        write(OUT/(arm+"-result.json"),outcome)
    # Same source exposure manifest by immutable batch digest, not equal gradients.
    need([z["batch_sha256"] for z in exposure["context_control"]]==
         [z["batch_sha256"] for z in exposure["proportional_candidate"]],"R3_MATCHED_DATA")
    need(c.filehash(g67.load_protocol()["baseline"]["checkpoint_path"])==r2.PARENT,"R3_PARENT_CHANGED")
    a=outcomes["context_control"];b=outcomes["proportional_candidate"]
    growth_gain=b["semantic_relative_nll_gain"]-a["semantic_relative_nll_gain"]
    # A preferred research arm is still pending a separate independent exam.
    preference=("proportional_candidate" if b["local_dual_pass"] and (not a["local_dual_pass"] or growth_gain>=RISK)
                else "context_control" if a["local_dual_pass"] else None)
    report=p.seal({"schema":"janus.registry.assimilation.r3.matched.result.v1",
        "status":"HOLD_INDEPENDENT_EXAM_AND_NIMB_CUSTODY" if preference else "HOLD_PROTECTED_REDESIGN",
        "run":os.environ["GITHUB_RUN_ID"],"plan":plan["sha256"],"parent":r2.PARENT,
        "baseline":before,"arms":outcomes,"growth_semantic_gain_difference":growth_gain,
        "preferred_research_arm":preference,"same_batch_digests":True,
        "independent_exam":False,"functional_application_proved":False,"production_authority":False,
        "promotion_count_delta":0,"admitted_documents":0,"gs_delta":0})
    for arm,events in exposure.items():
        for e in events:
            for role in ("fresh","semantic","replay"):
                meta=e[role];row=paths[meta["path"]]
                d=r2.ledger_row(docs,row)
                d["attempts"].append({"run":os.environ["GITHUB_RUN_ID"],"arm":arm,"role":role,
                    "proposal":e["proposal"],**{k:v for k,v in meta.items() if k not in ("path","source_sha256")},
                    "outcome":"FIT_ACCEPTED_PENDING_EXAM" if e["accepted_fit_update"] else "TRANSACTION_ROLLED_BACK"})
    for h in {z["sha256"] for z in held+facts}:
        r2.ledger_row(docs,rows[h])["status"]="RESERVED_R3_EXAM"
    ledger=p.seal({"schema":"janus.registry.document_ledger.v1",
        "previous":old_ledger["sha256"],"source_commit":r2.REGISTRY_COMMIT,
        "r3_result":report["sha256"],"eligible_unique_documents":len(rows),"documents":docs,
        "admitted_documents":0,"admitted_bytes":0,"next_phase":report["status"],"production_authority":False})
    write(STATE/"exposure.json",exposure)
    write(STATE/"ledger.json",ledger)
    write(STATE/"result.json",report)
    write(OUT/"result.json",report)
    write(OUT/"ledger.json",ledger)
    print("REGISTRY_R3_MATCHED_RESULT="+json.dumps(report,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
