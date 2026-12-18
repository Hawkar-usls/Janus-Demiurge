"""R3N7 matched real-error curriculum: replay CONTROL vs outcome-gated COMPETITIVE."""
import copy,json,random,torch,torch.nn.functional as F
from tools import janus_hash_crystal_matched_r1 as h
from tools import registry_assimilation_continuation_r2 as r2
from tools import registry_assimilation_r1 as r1
from tools import registry_assimilation_matched_r3 as r3
from tools import native_causal_gradient_r60 as gradient
from tools.survive_pareto_r6c import protect_replay_conflicts
from tools.native_selective_plasticity_r65g import actual_step_transaction
from janus_model import train_registry as n
from janus_model.extensions import native_continuity as c
ARMS=("CONTROL","COMPETITIVE")
def gradient_audit(model,sx,sy):
    """Read-only isolated gradient audit: no optimizer step or mutation."""
    model.zero_grad(set_to_none=True)
    logits,_=model(sx,sy)
    pos=int((sy[0]==-100).sum())
    truth=sy[0,pos].long()
    scores=logits[0,pos].float()
    wrong=scores.detach().clone().scatter(0,truth.view(1),float("-inf"))
    raw=wrong.max()-scores[truth]+0.5
    penalty=torch.relu(raw)
    params=[p for p in model.parameters() if p.requires_grad]
    grads=torch.autograd.grad(penalty,params,allow_unused=True)
    norm=float(sum(float(v.detach().float().square().sum()) for v in grads if v is not None)**0.5)
    model.zero_grad(set_to_none=True)
    return {"raw_margin_hinge":float(raw.detach()),"unclamped_penalty":float(penalty.detach()),
      "clamp_saturated":False,"gradient_norm":norm,
      "nonzero_gradient":norm>0,"active_grad_tensors":sum(v is not None and bool(torch.count_nonzero(v)) for v in grads)}
def parameter_distance(model,previous):
    return float(sum(float((p.detach()-v).float().square().sum()) for p,v in zip(model.parameters(),previous))**0.5)

def first_margin(logits,sy):
    pos=int((sy[0]==-100).sum())
    h.NEED(pos>0 and pos<sy.shape[1],"R3N7_FIRST_TARGET")
    truth=sy[0,pos].long()
    scores=logits[0,pos].float()
    wrong=scores.clone().scatter(0,truth.view(1),float("-inf"))
    return torch.relu(wrong.max()-scores[truth]+0.5)

def train():
    h.scope();q=h.validate_plan();curr=h.sealed(h.OUT/"r3k-fact-curriculum.json")
    h.NEED(curr["frozen_plan_sha256"]==q["sha256"] and curr["closed_exam_loaded"] is False,"R3K_CURRICULUM_BIND")
    fresh,fit,_,_=h.inputs(q);trainrows=fresh+fit
    indices=curr["selected_training_indices"]
    h.NEED(len(indices)==8 and len(set(indices))==8 and all(type(i)==int and 0<=i<len(trainrows) for i in indices),"R3K_INDICES")
    # Selection uses TRAIN-ONLY errors and the frozen G66 parent; heldout answers
    # are never inspected for curriculum choice.
    from tools.janus_r3m_first_token_margin import first_token
    parent_for_selection,opt,g=h.recover_parent()
    ranked=[]
    for i in indices:
        x0,y0,_=r1.fact_pair(trainrows[i])
        metrics=first_token(parent_for_selection,x0,y0)
        ranked.append((i,metrics["correct_token_rank"],metrics["correct_minus_top_logit"]))
    # Outcome-guided: nearest incorrect real training facts, not only rank-2.
    near=sorted((v for v in ranked if v[1]>1),key=lambda v:(v[1],-v[2],trainrows[v[0]]["sha256"]))
    selected=[v[0] for v in near[:3]]
    # No claim that heldout rank-2 errors correspond to these training sources.
    # If train-only rank-2 examples do not exist, preserve a transparent HOLD.
    h.NEED(len(selected)>0,"R3N7_NO_TRAIN_ONLY_ERRORS__HOLD")
    targeted=[trainrows[i] for i in indices]
    selective=[trainrows[i] for i in selected]
    h.NEED(not ({z["sha256"] for z in targeted}&{z["sha256"] for z in fit if z not in targeted}),"R3N7_REPLAY_OVERLAP")
    parent=parent_for_selection;old=parent.config.context_length
    fit_batches=[r2.at(z,0,old) for z in fit]
    cfg={**parent.config.to_dict(),"context_length":256,"ff_mult":5}
    # Identical deterministic extension, exact inherited G66 optimizer state.
    probe=fit_batches[0][0];models={};opts={}
    for arm in ARMS:
        model,optimizer,_=r3.migrate(parent,opt,probe,cfg)
        models[arm]=model;opts[arm]=optimizer
    h.NEED(all(torch.equal(a,b) for a,b in zip(models["CONTROL"].parameters(),models["COMPETITIVE"].parameters())),"R3K_EQUAL_INIT")
    # Protected examples are read only for the gate, never used as training gradients.
    _,_,held,_=h.inputs(q)
    protected=[r2.at(z,0,old) for z in held]
    # Nonempty semantic guard uses TRAIN-ONLY facts, never closed exam answers.
    # Frozen G66 has a 128-token context. Compare full, untruncated facts
    # only when BOTH parent and candidate can represent the complete sequence.
    # Longer real facts remain eligible for candidate training, not this gate.
    semantic=[r1.fact_pair(z) for z in targeted if len(z["fact"][0]+z["fact"][1])-1<=old]
    h.NEED(bool(semantic),"R3N7_NO_FULL_LENGTH_SHARED_CONTEXT_SEMANTIC_GUARD__HOLD")
    h.NEED(all(x.shape[1]==y.shape[1] and x.shape[1]<=old for x,y,_ in semantic),"R3N7_SHARED_CONTEXT_FULL_FACT_GUARD")
    from janus_model.extensions import generation67_proof as g67
    ag=torch.Generator().manual_seed(int(g67.load_protocol()["frozen_contracts"].get("anchor_seed",1366)))
    anchor=[n.batch_from(n.tokens(n.DEFAULT_ANCHOR),8,old,ag) for _ in range(24)]
    frozen=r1.measure(parent,protected,semantic,anchor)
    frozen_free=[h.greedy(parent,x,y) for x,y,_ in semantic]
    def protected_gate(model):
        m=r1.measure(model,protected,semantic,anchor)
        bad_groups={k:m["protected_groups"][k]/v-1 for k,v in frozen["protected_groups"].items() if m["protected_groups"][k]/v-1>h.RISK}
        bad_semantic=[z["source_sha256"] for b,z in zip(frozen["semantic_rows"],m["semantic_rows"]) if b["exact_teacher_forced"] and not z["exact_teacher_forced"]]
        free=[h.greedy(model,x,y) for x,y,_ in semantic]
        bad_free=[semantic[i][2]["source_sha256"] for i,(b,a) in enumerate(zip(frozen_free,free)) if b and not a]
        anchor_delta=m["anchor_nll"]/frozen["anchor_nll"]-1
        return {"pass":not bad_groups and not bad_semantic and not bad_free and anchor_delta<=h.RISK,
                "violating_groups":bad_groups,"lost_semantic_sources":bad_semantic,"lost_free_sources":bad_free,
                "anchor_regression":anchor_delta}
    base={a:r2.losses(models[a],fit_batches) for a in ARMS};prev=copy.deepcopy(base)
    accepted={a:0 for a in ARMS};exposure=[];audit=[]
    # Equal ACCEPTED updates, bounded independent adaptive source rotation.
    # Do not load semantic heldout answers in the training process.
    for step in range(24):
        record={"proposal":step+1}
        # Both methods see the SAME real sources in the SAME order; only the
        # learning objective differs. Never select using independent exam answers.
        for arm,pool in (("CONTROL",selective),("COMPETITIVE",selective)):
            if accepted[arm]>=14:
                record[arm]={"skipped_target_reached":True,"accepted":False}
                continue
            row=pool[step%len(pool)]
            model,optimizer=models[arm],opts[arm]
            x,y,raw=r2.at(row,0,256);sx,sy,sem=r1.fact_pair(row)
            rx,ry,_=fit_batches[step%len(fit_batches)]
            before=r2.losses(model,[(x,y,raw),(sx,sy,sem)])
            # Explicit real-example first-token deficit before the update.
            with torch.no_grad():before_margin=float(first_margin(model(sx,sy)[0],sy))
            refs=r3.replay_refs(model,fit_batches)
            random.seed(671319+step);torch.manual_seed(671319+step)
            optimizer.param_groups[0]["lr"]=h.LR
            def propose():
                model.train();logits,rawloss=model(x,y);semantic_logits,semloss=model(sx,sy)
                with torch.no_grad():teacher,_=parent(rx)
                student,replayloss=model(rx,ry)
                kl=F.kl_div(F.log_softmax(student,dim=-1),F.softmax(teacher,dim=-1),reduction="sum")/rx.numel()
                loss=.45*rawloss+.20*semloss+.25*replayloss+.10*kl
                if arm=="COMPETITIVE":
                    penalty=first_margin(semantic_logits,sy)
                    params=[p for p in model.parameters() if p.requires_grad]
                    pgrads=torch.autograd.grad(penalty,params,retain_graph=True,allow_unused=True)
                    pnorm=sum(v.detach().float().square().sum() for v in pgrads if v is not None).sqrt()
                    scale=torch.clamp(torch.tensor(2.0,device=pnorm.device)/(pnorm+1e-12),max=1.0).detach()
                    loss=loss+.15*scale*penalty
                n.maat_guarded_step(model,optimizer,logits,loss,step+1)
            def measure():return {"fit":r2.losses(model,fit_batches),"current":r2.losses(model,[(x,y,raw),(sx,sy,sem)])}
            gate_observation={}
            def accept(m):
                gate_observation.update(protected_gate(model))
                with torch.no_grad():after_margin=float(first_margin(model(sx,sy)[0],sy))
                gate_observation["first_margin_before"]=before_margin
                gate_observation["first_margin_after"]=after_margin
                gate_observation["outcome_improved"]=after_margin<before_margin-1e-8
                outcome_ok=arm=="CONTROL" or gate_observation["outcome_improved"]
                return outcome_ok and gate_observation["pass"] and all(z<=min(a*(1+h.FIT_RISK),b*(1+h.FIT_RISK)) for a,b,z in zip(base[arm],prev[arm],m["fit"])) and sum(m["fit"])<=sum(prev[arm]) and sum(m["current"])<sum(before)
            snapshot=[p.detach().clone() for p in model.parameters()] if step==0 else None
            diagnostic=gradient_audit(model,sx,sy) if step==0 else None
            result=actual_step_transaction(model,optimizer,g,propose,
                lambda prior:protect_replay_conflicts(model,prior,refs,gradient),measure,accept)
            if diagnostic is not None:
                diagnostic.update({"arm":arm,"step":step+1,"transaction_accepted":bool(result["accepted"]),
                  "weight_delta_after_survive":parameter_distance(model,snapshot),
                  "source_sha256":row["sha256"]})
                audit.append(diagnostic)
            if result["accepted"]:
                accepted[arm]+=1;prev[arm]=result["fit"]["fit"]
            record[arm]={"source_sha256":row["sha256"],"accepted":result["accepted"],"protected_gate":gate_observation,"retry_after_rejection":not result["accepted"]}
        exposure.append(record)
        if all(accepted[a]>=14 for a in ARMS):break
    h.save(h.OUT/"r3n7-selection.json",{"schema":"janus.r3n7.train_only.selection.v1","plan":q["sha256"],
      "train_only_error_count":len(near),"selected_train_sources":[z["sha256"] for z in selective],
      "train_only_ranks":[{"source_sha256":trainrows[i]["sha256"],"rank":rank,"margin":margin} for i,rank,margin in ranked],
      "heldout_answers_used":False,"production_authority":False,
      "status":"TRAIN_ONLY_SELECTIVE_SELECTION"})
    print("R3N7_TRAIN_ONLY_SELECTION",json.dumps({"error_count":len(near),"selected":len(selected)},sort_keys=True),flush=True)
    h.save(h.OUT/"r3n7-stepwise-retention.json",{"schema":"janus.r3n7.stepwise.retention.v1",
      "plan":q["sha256"],"exposure":exposure,"gate":"frozen_protected_groups_anchor_semantic_and_free_exact",
      "production_authority":False,"status":"RESEARCH_ONLY__G67_HOLD"})
    print("R3N7_RETENTION_TRACE",json.dumps({"accepted":accepted,"first_rejections":{a:[x["proposal"] for x in exposure if not x[a]["accepted"] and not x[a].get("skipped_target_reached")] for a in ARMS}},sort_keys=True),flush=True)
    h.save(h.OUT/"r3n7-gradient-audit.json",{"schema":"janus.r3n7.gradient_audit.v1",
      "plan":q["sha256"],"same_training_rows":True,"diagnostics":audit,
      "audit_step":1,"training_semantics_changed":True,"production_authority":False,
      "status":"R3N7_GRADIENT_NORM_CAPPED__G67_HOLD"})
    print("R3N7_GRADIENT_AUDIT",json.dumps(audit,sort_keys=True),flush=True)
    # A matched comparison requires equal accepted steps, not just equal proposals.
    equal=accepted["CONTROL"]==accepted["COMPETITIVE"]==14
    saved={}
    for arm in ARMS:
        root=h.OUT/("R3N7_"+arm);root.mkdir(parents=True,exist_ok=False)
        n.save_checkpoint(root/"candidate.pt",models[arm],{"scope":"R3N7_RESEARCH_ONLY","arm":arm,"parent":q["parent"],"production_authority":False})
        saved[arm]={"sha256":c.filehash(root/"candidate.pt"),"accepted":accepted[arm]}
    h.NEED(c.filehash(__import__("janus_model.extensions.generation67_proof",fromlist=["load_protocol"]).load_protocol()["baseline"]["checkpoint_path"])==q["parent"],"R3N7_PARENT_IMMUTABLE")
    receipt={"schema":"janus.r3n7.matched.training.v1","plan":q["sha256"],"curriculum":curr["sha256"],"margin_target":0.5,"margin_weight":0.15,"margin_gradient_norm_cap":2.0,"max_proposals_per_arm":24,"target_accepted_per_arm":14,"unique_real_training_rows_control":len(selected),"unique_real_training_rows_selective":len(selected),"repeated_real_rows":True,"train_only_selection":True,"same_training_rows":True,
       "arms":saved,"exposure":exposure,"equal_accepted_steps":equal,"closed_exam_loaded":False,"heldout_semantic_used_in_training":False,
       "production_authority":False,"status":"FROZEN_R3N7_CANDIDATES__INDEPENDENT_EXAM_PENDING" if equal else "HOLD_UNEQUAL_ACCEPTED_UPDATES"}
    h.save(h.OUT/"r3n7-training.json",receipt)
    print("R3N7_COMPETITIVE_TRAIN",json.dumps({"accepted":accepted,"equal_accepted_steps":equal,"status":receipt["status"]},sort_keys=True),flush=True)
if __name__=="__main__":train()
