"""R6.0A: actual native per-layer gradient interference and matched interventions.
Training-only historical memory; evaluation corpora never enter backward passes.
No production promotion, predictor or independent EGO claim.
"""
import argparse,gzip,json,math,os,time
from pathlib import Path
import torch
from janus_model import train_registry as n
from janus_model.extensions import native_continuity as c,native_portable as p
from tools import native_hereditary_optimization_r58 as h
ROOT=h.ROOT
PREV=h.DEST
DEST=ROOT/"r60-gradient"
OUT=Path("runtime/r60")
CORPUS=Path("runtime/r60-corpus")
OLD=Path("runtime/r56-replay")
SEEDS=(20261215,20261216)
STEPS=12
LR=.000015
ARMS={"RESET":(False,LR,"identity"),"RESET_LOW_LR":(False,LR/2,"identity"),"ADAPTIVE_LOW_LR":(True,LR/2,"identity"),"PROJECTION":(True,LR/2,"projection"),"REPLAY":(True,LR/2,"replay")}
EPS=1e-20
need=h.need
read=h.read
write=h.write

def groups(model):
    result={}
    for name,param in model.named_parameters():
        parts=name.split(".")
        key=".".join(parts[:3]) if name.startswith("blocks.layers.") else parts[0]
        result.setdefault(key,[]).append((name,param))
    return result

def geometry(a,b):
    aa=sum(float(x.double().square().sum()) for x in a)
    bb=sum(float(x.double().square().sum()) for x in b)
    ab=sum(float((x.double()*y.double()).sum()) for x,y in zip(a,b))
    need(all(math.isfinite(v) for v in (aa,bb,ab)),"R60_GEOMETRY_FINITE")
    return {"dot":ab,"new_norm":math.sqrt(aa),"memory_norm":math.sqrt(bb),"cosine":ab/(math.sqrt(aa*bb)+EPS) if aa>0 and bb>0 else None}

def atlas_global_projection(model,mem,policy,obs):
    """A-GEM or symmetric two-objective PCGrad; actual train-only gradients.
    PCGrad uses the mean rather than sum to match the replay control scale.
    This is gradient geometry, not a guarantee of AdamW parameter descent.
    """
    need(policy in ("atlas-agem","atlas-pcgrad"),"ATLAS_POLICY")
    items=list(model.named_parameters())
    with torch.no_grad():
        need(all(q.grad is not None and k in mem and q.grad.shape==mem[k].shape
                 for k,q in items),"ATLAS_GRADIENT_BIND")
        a=[q.grad.detach().clone() for _,q in items]
        b=[mem[k].detach() for k,_ in items]
        x=geometry(a,b)
        aa=x["new_norm"]**2;bb=x["memory_norm"]**2;ab=x["dot"]
        ca=ab/bb if ab<0 and bb>0 else 0.
        cb=ab/aa if ab<0 and aa>0 else 0.
        need(math.isfinite(ca) and math.isfinite(cb),"ATLAS_COEFFICIENT")
        for (_,q),u,v in zip(items,a,b):
            first=u-ca*v
            if policy=="atlas-agem":
                q.grad.copy_(first)
            else:
                q.grad.copy_((first+v-cb*u)*.5)
            need(bool(torch.isfinite(q.grad).all()),"ATLAS_FINITE")
        z=[q.grad.detach().clone() for _,q in items]
        y=geometry(z,b)
        need(y["dot"]>=-1e-6*(y["new_norm"]*y["memory_norm"]+EPS),"ATLAS_MEMORY_PROJECTION_RESIDUAL")
        if policy=="atlas-pcgrad":
            other=geometry(z,a)
            need(other["dot"]>=-1e-6*(other["new_norm"]*other["memory_norm"]+EPS),"ATLAS_NEW_PROJECTION_RESIDUAL")
        layer={}
        for key,group in groups(model).items():
            lookup={k:i for i,(k,_) in enumerate(items)}
            ii=[lookup[k] for k,_ in group]
            layer[key]={"before":geometry([a[i] for i in ii],[b[i] for i in ii]),
                        "after":geometry([z[i] for i in ii],[b[i] for i in ii]),
                        "parameters":sum(q.numel() for _,q in group)}
        obs.update(layers=layer,global_before=x,global_after=y,
                   atlas_projection={"policy":policy,"conflict":ab<0,
                                     "current_on_memory":ca,"memory_on_current":cb,
                                     "scope":"FULL_PARAMETER_VECTOR__TWO_TRAIN_ONLY_OBJECTIVES"})
 
def transform(model,mem,policy,obs,router=None,fractions=None):
    if policy in ("atlas-agem","atlas-pcgrad"):
        need(router is None and fractions is None,"ATLAS_ROUTING_ISOLATION")
        return atlas_global_projection(model,mem,policy,obs)
    before=[];after=[];refs=[];layer={}
    with torch.no_grad():
        for key,items in groups(model).items():
            a=[q.grad.detach().clone() for _,q in items];b=[mem[name] for name,_ in items]
            x=geometry(a,b)
            chosen=policy if fractions is None else 'mix:'+str(fractions[key])
            prediction=None
            if router is not None:
                chosen,prediction=router.choose(key,x,obs,policy)
            if chosen=="projection" and x["dot"]<0 and x["memory_norm"]>0:
                scale=x["dot"]/(x["memory_norm"]**2+EPS)
                for (_,q),m in zip(items,b):q.grad.add_(m,alpha=-scale)
            elif chosen=="replay":
                for (_,q),m in zip(items,b):q.grad.mul_(.5).add_(m,alpha=.5)
            elif chosen.startswith("mix:"):
                lam=float(chosen.split(":",1)[1])
                need(lam in (0.,.25,.5,.75,1.),"R62_MIX_BOUND")
                for (_,q),m in zip(items,b):q.grad.mul_(1.-lam).add_(m,alpha=lam)
            z=[q.grad.detach().clone() for _,q in items]
            y=geometry(z,b)
            if chosen=="projection":
                need(y["dot"]>=-1e-6*(y["new_norm"]*y["memory_norm"]+1e-20),"R60_PROJECTION_RESIDUAL")
            layer[key]={"before":x,"after":y,"parameters":sum(q.numel() for _,q in items)}
            if prediction is not None:layer[key]["routing"]=prediction
            before+=a;after+=z;refs+=b
    obs.update(layers=layer,global_before=geometry(before,refs),global_after=geometry(after,refs))

def main(*,predictive=False,mixture=False,acquisition=False,hereditary=False,knowledge=False,knowledge_dose=False,hero=False,atlas=False):
    # Same native training loop, same MAAT and immutable custody. R6.1 changes
    # only the bounded research policy, not the live checkpoint or gate.
    need(not (predictive and mixture) and (not acquisition or mixture) and (not hereditary or acquisition) and (not knowledge or (acquisition and not hereditary)),"R62_MODE")
    need(not knowledge_dose or knowledge,"R64B_MODE")
    need(not hero or (hereditary and not knowledge and not predictive),"HERO_R2_MODE")
    need(not atlas or not any((predictive,mixture,acquisition,hereditary,knowledge,knowledge_dose,hero)),"ATLAS_MODE")
    DEST=ROOT/("atlas-r9-gradient" if atlas else "hero-r2" if hero else "r64b-dose" if knowledge_dose else "r64-knowledge" if knowledge else "r63-hereditary" if hereditary else "r62b-acquisition" if acquisition else "r62-homeostasis" if mixture else "r61-routing" if predictive else "r60-gradient")
    OUT=Path("runtime/atlas-r9-gradient" if atlas else "runtime/hero-r2" if hero else "runtime/r64b" if knowledge_dose else "runtime/r64" if knowledge else "runtime/r63" if hereditary else "runtime/r62b" if acquisition else "runtime/r62" if mixture else "runtime/r61" if predictive else "runtime/r60")
    SEEDS=(20261301,20261302) if hero else (20261227,20261228) if knowledge_dose else (20261225,20261226) if knowledge else (20261223,20261224) if hereditary else (20261221,20261222) if acquisition else (20261219,20261220) if mixture else (20261217,20261218) if predictive else globals()["SEEDS"]
    if atlas:SEEDS=(20261303,20261304)
    STEPS=8 if mixture else globals()["STEPS"]
    ARMS=({"NEW_ONLY":(True,LR/2,"mix:0"),"REPLAY_25":(True,LR/2,"mix:0.25"),"REPLAY_50":(True,LR/2,"mix:0.5"),"REPLAY_75":(True,LR/2,"mix:0.75"),"MEMORY_ONLY":(True,LR/2,"mix:1")} if mixture else
          {"REPLAY":(True,LR/2,"replay"),"PREDICTIVE":(True,LR/2,"predictive")} if predictive else globals()["ARMS"])
    if atlas:
        ARMS={"NEW_ONLY":(True,LR/2,"identity"),
              "REPLAY":(True,LR/2,"replay"),
              "LAYER_PROJECTION":(True,LR/2,"projection"),
              "A_GEM":(True,LR/2,"atlas-agem"),
              "PCGRAD_TWO_TASK_MEAN":(True,LR/2,"atlas-pcgrad")}
    if acquisition: ARMS={k:v for k,v in ARMS.items() if k!="REPLAY_25"}
    if hereditary: ARMS={"NEW_ONLY":(True,LR/2,"mix:0"),"REPLAY_25":(True,LR/2,"mix:0.25"),"REPLAY_50":(True,LR/2,"mix:0.5"),"MEMORY_ONLY":(True,LR/2,"mix:1"),"ADAPTIVE":(True,LR/2,"adaptive-preview")}
    if hero:
        # Every arm runs in every context; no forecast-based pruning.
        ARMS={"NEW_ONLY":(True,LR/2,"mix:0"),
              "REPLAY_25":(True,LR/2,"mix:0.25"),
              "REPLAY_50":(True,LR/2,"mix:0.5"),
              "REPLAY_75":(True,LR/2,"mix:0.75"),
              "MEMORY_ONLY":(True,LR/2,"mix:1"),
              "ADAPTIVE":(True,LR/2,"adaptive-preview"),
              "REPLAY_50_LOW_LR":(True,LR/4,"mix:0.5"),
              "REPLAY_50_HIGH_LR":(True,LR,"mix:0.5")}
    if knowledge: ARMS={"RANDOM_50":(True,LR/2,"mix:0.5"),"SURPRISE_50":(True,LR/2,"mix:0.5"),"VALUE_50":(True,LR/2,"mix:0.5"),"MEMORY_ONLY":(True,LR/2,"mix:1")}
    if knowledge_dose: ARMS={"RANDOM_50":(True,LR/2,"mix:0.5"),"DOC_50":(True,LR/2,"mix:0.5"),"DOC_25":(True,LR/2,"mix:0.25"),"MEMORY_ONLY":(True,LR/2,"mix:1")}
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","R60_SCOPE")
    c.configure()
    router=None
    if predictive:
        from tools.native_predictive_gradient_r61 import Router
        router=Router.from_archive(ROOT/"r60-gradient")
    prior=read(PREV/"result.json");cold=read(PREV/"cold.json");archive=read(PREV/"r59-evidence/receipt.json");prevplan=read(PREV/"plan.json")
    need(all(p.verify(x) for x in (prior,cold,archive,prevplan)) and cold["result_sha256"]==archive["result_sha256"]==prior["sha256"] and len(cold["checked"])==len(archive["archives"])==14 and archive["observed_safe_action"]=="HOLD","R60_PREDECESSORS")
    old=h.load_sources()
    source=OUT/"source";source.mkdir(parents=True,exist_ok=False)
    c.atomic(source/"latest.json",(h.REC/"continuity.bin").read_bytes())
    wrap=read(source/"latest.json");ident=wrap["manifest"]["identity"];seal=wrap["manifest"]["sha256"]
    state,manifest=c.read(source,ident,seal)
    need(manifest["payload_sha256"]==h.PAYLOAD and manifest["step"]==24 and ident["implementation"]["model.py"]==c.filehash("janus_model/model.py"),"R60_SOURCE")
    parent=ROOT/"candidate.pt"
    active_parent=None
    need(c.filehash(parent)==h.CANDIDATE,"R60_CANDIDATE")
    if atlas:
        # Reproduce the old experiment in its own archive, without pretending
        # the old production parent is still current or replacing any weights.
        original=read(ROOT/"r60-gradient"/"plan.json")
        need(p.verify(original) and original["sha256"]=="4385e6b8eda22277a475926222654959633a24c3e94796b010e230a730d114b1"
             and original["source"]=="6fafa6ebec12a619018d63dc0a1441a86df857ac"
             and original["production_parent"]==h.PARENT,"ATLAS_HISTORICAL_PLAN")
        import hashlib
        ref=original["source"]
        need(hashlib.sha256(h.git("show",ref+":janus_model/checkpoints/promoted.pt")).hexdigest()==h.PARENT
             and json.loads(h.git("show",ref+":janus_model/state/JANUS_MODEL_STATE.json"))["checkpoint_sha256"]==h.PARENT,
             "ATLAS_HISTORICAL_PARENT")
        active_parent=read("janus_model/state/JANUS_MODEL_STATE.json")["checkpoint_sha256"]
        need(c.filehash("janus_model/checkpoints/promoted.pt")==active_parent,"ATLAS_LIVE_PARENT")
    else:
        need(c.filehash("janus_model/checkpoints/promoted.pt")==h.PARENT,"R60_PARENT")
    args=argparse.Namespace(train=CORPUS/"train.txt",holdout=CORPUS/"holdout.txt",corpus_manifest=CORPUS/"corpus_manifest.json",anchor=n.DEFAULT_ANCHOR,steps=STEPS,batch_size=12,lr=LR)
    corpus=read(args.corpus_manifest);oldmanifest=read(OLD/"corpus_manifest.json")
    memory=OLD/"memory.txt";ret=ROOT/"evaluation-inputs/adaptive.bin";additional=PREV/"additional.bin"
    need(c.filehash(OLD/"train.txt")==ident["train"] and c.filehash(memory)==oldmanifest["memory_v2_admission"]["source_training_sha256"] and (OLD/"train.txt").read_bytes().endswith(memory.read_bytes()),"R60_EXACT_TRAIN_MEMORY")
    need(corpus["source_commit"]==h.REG and corpus["keymaster_contributor_count"]==8 and corpus["anchor_is_training_source"] is False and c.filehash(args.holdout)==c.filehash(ret)==prevplan["holdout_sha256"] and c.filehash(args.anchor)==prevplan["anchor_sha256"] and c.filehash(additional)==prevplan["additional_sha256"],"R60_EVAL_FIREWALL")
    # Exact document-level disjointness: the old supplement was admitted to train only.
    import re
    mem_ids=set(re.findall(rb'sha256=([a-f0-9]{64})',memory.read_bytes()))
    eval_bytes=[q.read_bytes() for q in (ret,args.anchor,additional)]
    eval_ids=set().union(*(set(re.findall(rb'sha256=([a-f0-9]{64})',q)) for q in eval_bytes))
    need(mem_ids and not mem_ids&eval_ids and all(memory.read_bytes() not in q for q in eval_bytes),"R60_MEMORY_EVAL_OVERLAP")
    os.environ["JANUS_NEURAL_ACTIVITY_SOURCE"]=h.git("rev-parse","HEAD").decode().strip()
    plan=p.seal({"schema":"janus.causal.gradient.plan.r60.v1","run":os.environ["GITHUB_RUN_ID"],"source":os.environ["JANUS_NEURAL_ACTIVITY_SOURCE"],"candidate":h.CANDIDATE,"production_parent":h.PARENT,"source_payload":h.PAYLOAD,"r58_result":prior["sha256"],"r58_cold":cold["sha256"],"r59_archive":archive["sha256"],"train_sha256":c.filehash(args.train),"memory_sha256":c.filehash(memory),"historical_train_sha256":ident["train"],"memory_documents":len(mem_ids),"memory_bytes":memory.stat().st_size,"memory_pack_is_substring_of_current_train":memory.read_bytes() in args.train.read_bytes(),"holdout_sha256":c.filehash(ret),"anchor_sha256":c.filehash(args.anchor),"additional_sha256":c.filehash(additional),"manifest_sha256":c.filehash(args.corpus_manifest),"seeds":list(SEEDS),"steps_per_arm":STEPS,"batch_size":12,"arms":{k:list(v) for k,v in ARMS.items()},"maximum_updates":len(SEEDS)*len(ARMS)*STEPS,"maximum_backward_evaluations":2*len(SEEDS)*len(ARMS)*STEPS,"scope":"current registry+KEYMASTER versus exact historical train-only supplement; no semantic novelty claim; matched interventions on historical candidate, not active promotion","authority":False,"production_promotion":False})
    if atlas:
        original=read(ROOT/"r60-gradient"/"result.json")
        original_plan=read(ROOT/"r60-gradient"/"plan.json")
        need(p.verify(original) and p.verify(original_plan)
             and original["plan_sha256"]==original_plan["sha256"]
             and original["gradient_updates"]==120
             and original["eligible_across_both_seeds"]==["REPLAY"],"ATLAS_R60_NEGATIVE_BIND")
        need(all(plan[k]==original_plan[k] for k in
                 ("candidate","production_parent","train_sha256","memory_sha256",
                  "holdout_sha256","anchor_sha256","additional_sha256","manifest_sha256")),
             "ATLAS_MATCHED_HISTORICAL_INPUTS")
        plan=p.seal({**{k:v for k,v in plan.items() if k!="sha256"},
                     "schema":"janus.atlas.r9.gradient.plan.v1",
                     "prior_r60_result":original["sha256"],
                     "before_registry_commit":"f8c7f0bed28ea6b6d1aec90f746c8bb627eb9fcc",
                     "atlas_registry_commit":"08ffbc62726c27f1761118e2588b4c79cb164161",
                     "optimizer_origin":"SAME_INHERITED_DAMPED_MOMENTS_ALL_ARMS",
                     "historical_parent_commit":original_plan["source"],"active_parent_guard":active_parent,
                     "scope":"Fresh seeds on same historical data; five matched policies and two train-only gradients per step; not independent future MAAT."})
    if predictive:
        source_plan=read(ROOT/"r60-gradient"/"plan.json")
        need(p.verify(source_plan) and all(plan[k]==source_plan[k] for k in ("candidate","production_parent","train_sha256","memory_sha256","holdout_sha256","anchor_sha256","additional_sha256","manifest_sha256")),"R61_MATCHED_INPUTS")
        plan=p.seal({**{k:v for k,v in plan.items() if k!="sha256"},"schema":"janus.causal.gradient.plan.r61.v1","r60_result_sha256":router.evidence["source_result_sha256"],"routing_predictor":router.evidence,"scope":"fresh-seed matched fixed replay versus frozen layer routing; same historical descendant and evaluation streams, no production authority"})
    cohorts=None
    if mixture:
        from tools.native_replay_homeostasis_r62 import build_cohorts
        prev61=read(ROOT/"r61-routing"/"result.json");plan61=read(ROOT/"r61-routing"/"plan.json")
        need(p.verify(prev61) and p.verify(plan61) and prev61["plan_sha256"]==plan61["sha256"] and prev61["gradient_updates"]==48 and prev61["routing_enabled"] is False and all(a["gate"]["promote"] for a in prev61["arms"]),"R62_PREDECESSOR")
        fixed_keys=("candidate","production_parent","memory_sha256","holdout_sha256","anchor_sha256","additional_sha256")
        need(all(plan[k]==plan61[k] for k in fixed_keys),"R62_FIXED_INPUTS")
        if not hero:
            need(all(plan[k]==plan61[k] for k in ("train_sha256","manifest_sha256")),"R62_PINNED_INPUTS")
        cohorts=build_cohorts(CORPUS,OUT,mem_ids,eval_ids,plan["train_sha256"],plan["manifest_sha256"])
        plan=p.seal({**{k:v for k,v in plan.items() if k!="sha256"},"schema":"janus.causal.gradient.plan.r62a.v1","r61_result_sha256":prev61["sha256"],"cohorts":[x["receipt"] for x in cohorts],"maximum_updates":len(cohorts)*len(SEEDS)*len(ARMS)*STEPS,"maximum_backward_evaluations":2*len(cohorts)*len(SEEDS)*len(ARMS)*STEPS,"scope":"two nonoverlapping complete registry document cohorts crossed with two matched fresh seeds; shared verified KEYMASTER/frontier suffix and same historical train-only memory; fixed mixture ladder before fitting a new predictor; no production authority"})
    acquisition_paths={}
    if acquisition:
        from tools.native_replay_acquisition_r62b import reserve_acquisition
        previous=read(ROOT/"r62-homeostasis"/"result.json")
        previous_plan=read(ROOT/"r62-homeostasis"/"plan.json")
        need(p.verify(previous) and p.verify(previous_plan) and previous["plan_sha256"]==previous_plan["sha256"] and previous["gradient_updates"]==160 and previous["context_count"]==4,"R62B_PREDECESSOR")
        need(all(plan[k]==previous_plan[k] for k in fixed_keys),"R62B_FIXED_INPUTS")
        if not hero:
            need(all(plan[k]==previous_plan[k] for k in ("train_sha256","manifest_sha256")),"R62B_PINNED_INPUTS")
            need([x["receipt"] for x in cohorts]==previous_plan["cohorts"],"R62B_COHORT_SOURCE")
        cohorts,acquisition_paths=reserve_acquisition(cohorts,OUT,memory.read_bytes(),eval_bytes)
        plan=p.seal({**{k:v for k,v in plan.items() if k!="sha256"},"schema":"janus.causal.gradient.plan.r62b.v1","r62a_result_sha256":previous["sha256"],"cohorts":[x["receipt"] for x in cohorts],"acquisition_eval_sha256":{k:c.filehash(v) for k,v in acquisition_paths.items()},"acquisition_min_relative_gain":.0005,"scope":"same historical parent; prospective document-disjoint cohort validation reserved before this trial; compare against matched MEMORY_ONLY; previously available registry material, not lifetime-unseen or independent EGO"})
    if hereditary:
        previous=read(ROOT/"r62b-acquisition"/"result.json")
        previous_plan=read(ROOT/"r62b-acquisition"/"plan.json")
        need(p.verify(previous) and p.verify(previous_plan) and previous["plan_sha256"]==previous_plan["sha256"] and previous["gradient_updates"]==128 and previous["acquisition"]["eligible_acquisition_across_contexts"]==[],"R63_NEGATIVE_EXPERIENCE")
        need(all(plan[k]==previous_plan[k] for k in (*fixed_keys,"acquisition_min_relative_gain")),"R63_FIXED_INPUTS")
        if not hero:
            need(all(plan[k]==previous_plan[k] for k in ("train_sha256","manifest_sha256","cohorts","acquisition_eval_sha256")),"R63_MATCHED_INPUTS")
        plan=p.seal({**{k:v for k,v in plan.items() if k!="sha256"},"schema":"janus.causal.gradient.plan.r63.v1","r62b_result_sha256":previous["sha256"],"r62b_negative_acquisition":True,"adaptive_policy":{"fractions":[0,.25,.5,.75,1],"memory_floor_fraction_of_fixed_replay_descent":.25,"preview_evaluations_per_adaptive_step":21,"max_parameter_displacement_error":2e-7,"source":"actual current AdamW moments, exact train-only gradients; analytic not learned"},"scope":"fresh seeds, same reserved cohort validation, fixed controls and per-layer AdamW lookahead; no production authority"})
    if knowledge:
        previous=read(ROOT/"r63-hereditary"/"result.json");previous_plan=read(ROOT/"r63-hereditary"/"plan.json")
        need(p.verify(previous) and p.verify(previous_plan) and previous["plan_sha256"]==previous_plan["sha256"] and previous["gradient_updates"]==160 and previous["acquisition"]["eligible_acquisition_across_contexts"]==[],"R64_NEGATIVE_PREDECESSOR")
        need(all(plan[k]==previous_plan[k] for k in ("candidate","production_parent","train_sha256","memory_sha256","holdout_sha256","anchor_sha256","additional_sha256","manifest_sha256","cohorts","acquisition_eval_sha256","acquisition_min_relative_gain")),"R64_PINNED_INPUTS")
        plan=p.seal({**{k:v for k,v in plan.items() if k!="sha256"},"schema":"janus.causal.gradient.plan.r64.v1","r63_result_sha256":previous["sha256"],"ranking":{"candidates_per_step":4,"registry_sequences_per_batch":8,"shared_keymaster_suffix_sequences":4,"probe_documents":8,"memory_weight":.5,"score":"cosine(candidate_gradient,train_only_probe_gradient)+0.5*cosine(candidate_gradient,historical_memory_gradient)","frozen_parent":True,"max_ranking_backward_evaluations":4*(STEPS*4+2)},"maximum_backward_evaluations":2*len(cohorts)*len(SEEDS)*len(ARMS)*STEPS+4*(STEPS*4+2),"scope":"paired frozen train-only document scoring, matched candidate pools, fixed replay fraction, unchanged reserved validation; no production authority"})
    if knowledge_dose:
        previous=read(ROOT/"r64-knowledge"/"result.json");previous_plan=read(ROOT/"r64-knowledge"/"plan.json")
        need(p.verify(previous) and p.verify(previous_plan) and previous["plan_sha256"]==previous_plan["sha256"] and previous["gradient_updates"]==128 and previous["acquisition"]["eligible_acquisition_across_contexts"]==[],"R64B_NEGATIVE_PREDECESSOR")
        need(all(plan[k]==previous_plan[k] for k in ("candidate","production_parent","train_sha256","memory_sha256","holdout_sha256","anchor_sha256","additional_sha256","manifest_sha256","cohorts","acquisition_eval_sha256","acquisition_min_relative_gain")),"R64B_PINNED_INPUTS")
        plan=p.seal({**{k:v for k,v in plan.items() if k not in ("sha256","ranking")},"schema":"janus.causal.gradient.plan.r64b.v1","r64_result_sha256":previous["sha256"],"dose":{"common_document_sequences":8,"suffix_or_extra_document_sequences":4,"memory_fractions":[.25,.5,1.],"ranking_backward_evaluations":0},"maximum_backward_evaluations":2*len(cohorts)*len(SEEDS)*len(ARMS)*STEPS,"scope":"matched native document and replay dose, diagnostic reuse of reserved validation; no production authority"})
    if hero:
        prior_hero=read(ROOT/"r64b-dose"/"result.json")
        prior_plan=read(ROOT/"r64b-dose"/"plan.json")
        need(p.verify(prior_hero) and p.verify(prior_plan) and prior_hero["plan_sha256"]==prior_plan["sha256"] and prior_hero["gradient_updates"]==128 and prior_hero["acquisition"]["eligible_acquisition_across_contexts"]==[],"HERO_NEGATIVE_EVIDENCE")
        need(all(plan[k]==prior_plan[k] for k in (*fixed_keys,"acquisition_min_relative_gain")),"HERO_FIXED_INPUTS")
        historical_keys=("train_sha256","manifest_sha256","cohorts","acquisition_eval_sha256")
        changed=[k for k in historical_keys if plan[k]!=prior_plan[k]]
        # A new experiment on an explicitly frozen current pack, not a historical replication.
        # Identical data across the eight arms is still enforced by paired_batch_sha256.
        need(corpus["keymaster_training_only"] is True,"HERO_TRAIN_ONLY")
        plan=p.seal({**{k:v for k,v in plan.items() if k!="sha256"},"historical_comparison":{"mode":"NEW_CORPUS_NOT_HISTORIC_REPLICATION" if changed else "EXACT_HISTORICAL_INPUTS","changed_fields":changed,"prior_plan_sha256":prior_plan["sha256"],"prior_train_sha256":prior_plan["train_sha256"],"prior_manifest_sha256":prior_plan["manifest_sha256"],"current_keymaster_contribution_sha256":corpus["keymaster_contribution_sha256"],"current_registry_source_digest":corpus["registry_source_digest"]}})
        plan=p.seal({**{k:v for k,v in plan.items() if k!="sha256"},"schema":"janus.hero.exhaustive.plan.r2.v1","registry_commit":"1fc94ea3a3e78b68625f384f6974f999bb39ce3f","r64b_negative_receipt":prior_hero["sha256"],"policy":"ALL_EIGHT_DECLARED_ARMS_EVERY_CONTEXT_NO_PRUNING","max_adaptive_preview_evaluations":len(cohorts)*len(SEEDS)*STEPS*21,"scope":"matched real historical candidate; 5 fixed replay fractions, adaptive preview, 2 alternative learning rates; newly reserved validation from fixed registry with current KEYMASTER suffix; may reuse earlier validation documents; no optimizer family or attention comparison, no independent EGO or production promotion"})
    h.DEST=DEST
    write(DEST/"plan.json",plan);h.publish([DEST/"plan.json"],reserve=True,atlas_active_parent=active_parent)
    original_train=args.train;original_manifest=args.corpus_manifest
    memstream=n.tokens(memory)
    streams={"adaptive":n.tokens(ret),"anchor":n.tokens(args.anchor),"additional":n.tokens(additional)}
    if acquisition: streams.update({k:n.tokens(v) for k,v in acquisition_paths.items()})
    baseline=h.evaluate(n.load_checkpoint(parent,expected_sha256=h.CANDIDATE)[0],streams)
    rows=[];files=[]
    if acquisition:
        for key,path in acquisition_paths.items():
            dest=DEST/(key+".bin");c.atomic(dest,path.read_bytes());files.append(dest)
    contexts=[(cohort,seed) for cohort in (cohorts or [None]) for seed in SEEDS]
    for seed_idx,(cohort,seed) in enumerate(contexts):
        args.train=cohort["train"] if cohort else original_train
        args.corpus_manifest=cohort["manifest"] if cohort else original_manifest
        train=n.tokens(args.train)
        bank=None
        if knowledge:
            if knowledge_dose:from tools.native_knowledge_dose_r64b import build_bank
            else:from tools.native_knowledge_acquisition_r64 import build_bank
            bank=build_bank(cohort,seed,STEPS,n.load_checkpoint(parent,expected_sha256=h.CANDIDATE)[0],memstream,plan["sha256"])
            bank_path=DEST/(cohort["receipt"]["cohort"]+"-"+str(seed)+"-bank.json")
            write(bank_path,bank["receipt"]);files.append(bank_path)
        matched=None
        names=list(ARMS)
        if seed_idx%2:names.reverse()
        for name in names:
            inherit,lr,policy=ARMS[name];label=(cohort["receipt"]["cohort"]+"-" if cohort else "")+f"{seed}-{name}"
            model,_=n.load_checkpoint(parent,expected_sha256=h.CANDIDATE)
            opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01);g=torch.Generator()
            offset=c.inherit_optimizer(source,ident,seal,model,opt,g,alpha=.5,beta=.5) if inherit else 0
            need(offset==(24 if inherit else 0),"R60_OFFSET")
            for group in opt.param_groups:group["lr"]=lr
            args.lr=lr
            n.seed_everything(seed);g.manual_seed(seed+1);mg=torch.Generator().manual_seed(seed+2)
            model.train()
            d=OUT/"arms"/label;os.environ["JANUS_NEURAL_ACTIVITY_DIR"]=str((d/"spans").resolve())
            identity=c.identity(args,h.CANDIDATE,seed,model.config.to_dict())
            identity.update(optimizer_step_offset=offset,gradient_policy=policy,plan_sha256=plan["sha256"],memory_sha256=plan["memory_sha256"],memory_seed=seed+2,arm=name)
            if cohort:identity["cohort"]=cohort["receipt"]["cohort"]
            if acquisition:identity["acquisition_eval_sha256"]=plan["acquisition_eval_sha256"]
            if bank:identity["candidate_bank_sha256"]=bank["receipt"]["sha256"]
            digest=p.digest(p.canonical(identity));trace=[];measurements=[];pair_hashes=[]
            start=time.monotonic_ns();cpu_start=time.process_time_ns()
            for step in range(1,STEPS+1):
                if bank:
                    if knowledge_dose:from tools.native_knowledge_dose_r64b import select
                    else:from tools.native_knowledge_acquisition_r64 import select
                    x,y,selection=select(bank,step,name)
                else:x,y=n.batch_from(train,args.batch_size,model.config.context_length,g)
                mx,my=n.batch_from(memstream,args.batch_size,model.config.context_length,mg)
                params=list(model.named_parameters())
                old_weights={key:q.detach().clone() for key,q in params}
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed+10000+step)
                    ml,mloss=model(mx,my)
                    need(bool(torch.isfinite(ml).all()) and bool(torch.isfinite(mloss)),"R60_MEMORY_LOSS")
                    memory_grads=torch.autograd.grad(mloss,[q for _,q in params])
                mem={key:grad.detach() for (key,_),grad in zip(params,memory_grads)}
                need(all(bool(torch.isfinite(v).all()) for v in mem.values()),"R60_MEMORY_GRADIENT")
                obs={"step":step,"memory_loss":float(mloss.detach()),"memory_batch_sha256":c.batch_digest(mx,my)}
                if bank:obs["document_selection"]=selection
                new_grads={};preview_delta=None
                def hook(m):
                    nonlocal preview_delta
                    if mixture:
                        new_grads.update({key:q.grad.detach().clone() for key,q in params})
                    fractions=None
                    if hereditary and policy=="adaptive-preview":
                        from tools.native_adaptive_heredity_r63 import choose
                        fractions,preview_delta,obs["hereditary_routing"]=choose(groups(m),opt,new_grads,mem)
                    transform(m,mem,policy,obs,router,fractions)
                with n.observe_neural_activity("TRAIN_STEP",digest,step):
                    logits,loss=model(x,y)
                    if router is not None:obs["new_loss"]=float(loss.detach())
                    value=n.maat_guarded_step(model,opt,logits,loss,step,training_identity=digest,gradient_transform=hook)
                need(all(q.grad is not None for _,q in params),"R60_MISSING_GRADIENT")
                with torch.no_grad():
                    delta={key:q.detach()-old_weights[key] for key,q in params}
                    obs["actual_memory_first_order_delta"]=sum(float((delta[k].double()*mem[k].double()).sum()) for k,_ in params)
                    if mixture:obs["actual_new_first_order_delta"]=sum(float((delta[k].double()*new_grads[k].double()).sum()) for k,_ in params)
                    if preview_delta is not None:
                        from tools.native_adaptive_heredity_r63 import verify_displacement
                        obs["hereditary_routing"].update(verify_displacement(preview_delta,delta,new_grads,mem))
                    for key,items in groups(model).items():
                        obs["layers"][key]["actual_memory_first_order_delta"]=sum(float((delta[k].double()*mem[k].double()).sum()) for k,_ in items)
                        if mixture:obs["layers"][key]["actual_new_first_order_delta"]=sum(float((delta[k].double()*new_grads[k].double()).sum()) for k,_ in items)
                batch=c.batch_digest(x,y);trace.append({"step":step,"batch_sha256":batch,"loss_hex":value.hex()})
                obs["new_loss"]=value;obs["new_batch_sha256"]=batch
                pair_hashes.append([batch,obs["memory_batch_sha256"]]);measurements.append(obs)
            wall=time.monotonic_ns()-start;cpu_ns=time.process_time_ns()-cpu_start
            comparison=[x[1] for x in pair_hashes] if bank else pair_hashes
            if matched is None:matched=comparison
            need(matched==comparison and len(opt.state)==28 and all(v["step"].item()==offset+STEPS for v in opt.state.values()),"R60_MATCHED_STEPS")
            receipt=c.save(d/"continuity",identity,model,opt,g,trace)
            # Extra memory generator state is not part of historical NIMB schema; preserve it separately.
            mg_bytes=bytes(mg.get_state().tolist())
            c.atomic(d/"memory-rng.bin",mg_bytes)
            check,_=n.load_checkpoint(parent,expected_sha256=h.CANDIDATE);co=torch.optim.AdamW(check.parameters(),lr=lr,weight_decay=.01);cg=torch.Generator()
            need(c.restore(d/"continuity",identity,receipt["manifest_sha256"],check,co,cg)==trace and all(torch.equal(v,check.state_dict()[k]) for k,v in model.state_dict().items()) and p.digest(p.pack(opt.state_dict())[1])==p.digest(p.pack(co.state_dict())[1]),"R60_RESTORE")
            losses=h.evaluate(model,streams)
            gate=n.promotion_gate(candidate_loss=losses["adaptive"],incumbent_loss=baseline["adaptive"],candidate_anchor_loss=losses["anchor"],incumbent_anchor_loss=baseline["anchor"])
            row=p.seal({"schema":"janus.causal.gradient.arm.r60.v1","arm":name,"seed":seed,"plan_sha256":plan["sha256"],"lr":lr,"policy":policy,"gradient_updates":STEPS,"memory_gradient_evaluations":STEPS,"missing_gradients":0,"parameters":n.parameter_count(model),"baseline":baseline,"losses":losses,"gate":gate,"additional_improved":losses["additional"]<baseline["additional"],"paired_batch_sha256":p.digest(p.canonical(pair_hashes)),"global_conflict_steps":sum(q["global_before"]["dot"]<0 for q in measurements),"layer_conflict_counts":{k:sum(q["layers"][k]["before"]["dot"]<0 for q in measurements) for k in measurements[0]["layers"]},"measurements":measurements,"train_wall_ns":wall,"continuity":receipt,"memory_rng_sha256":p.digest(mg_bytes),"authority":False,"production_promotion":False})
            if atlas:
                need(cpu_ns>0 and wall>0,"ATLAS_COST")
                row=p.seal({**{k:v for k,v in row.items() if k!="sha256"},
                            "schema":"janus.atlas.r9.gradient.arm.v1",
                            "train_cpu_ns":cpu_ns,"train_cpu_scope":"matched training loop including both gradients; excludes evaluation and custody"})
            if predictive:
                row=p.seal({**{k:v for k,v in row.items() if k!="sha256"},"schema":"janus.causal.gradient.arm.r61.v1","routing_predictor_sha256":router.evidence["sha256"],"routing_summary":router.summarize(measurements)})
            if mixture:
                row=p.seal({**{k:v for k,v in row.items() if k!="sha256"},"schema":"janus.causal.gradient.arm.r62a.v1","cohort":cohort["receipt"]["cohort"],"cohort_receipt_sha256":cohort["receipt"]["sha256"],"memory_fraction":None if policy=="adaptive-preview" else float(policy.split(":",1)[1]),"positive_memory_proxy_steps":sum(q["actual_memory_first_order_delta"]>0 for q in measurements),"positive_new_proxy_steps":sum(q["actual_new_first_order_delta"]>0 for q in measurements)})
            if hereditary:
                from tools.native_adaptive_heredity_r63 import summarize
                row=p.seal({**{k:v for k,v in row.items() if k!="sha256"},"schema":"janus.causal.gradient.arm.r63.v1","hereditary_routing":summarize(measurements)})
            if hero:
                need(cpu_ns>0 and wall>0,"HERO_COST")
                row=p.seal({**{k:v for k,v in row.items() if k!="sha256"},"schema":"janus.hero.exhaustive.arm.r2.v1","train_cpu_ns":cpu_ns,"train_cpu_scope":"training loop incl memory gradient and previews; excludes evaluation, restore and archive","new_training":True})
            if knowledge:
                row=p.seal({**{k:v for k,v in row.items() if k!="sha256"},"schema":"janus.causal.gradient.arm.r64.v1","candidate_bank_sha256":bank["receipt"]["sha256"],"memory_batch_sequence_sha256":p.digest(p.canonical(comparison)),"selected_documents":[x["document_selection"]["document_sha256"] for x in measurements],"selected_candidate_indices":[x["document_selection"]["index"] for x in measurements],"ranking_backward_evaluations_charged_to_context":bank["receipt"]["ranking_backward_evaluations"],"ranking_wall_ns":bank["receipt"]["wall_ns"]})
            write(d/"receipt.json",row);write(DEST/(label+".json"),row)
            blob=(d/"continuity/latest.json").read_bytes();packed=gzip.compress(blob,compresslevel=6,mtime=0);need(gzip.decompress(packed)==blob,"R60_ARCHIVE")
            c.atomic(DEST/(label+".continuity.json.gz"),packed);c.atomic(DEST/(label+".memory-rng.bin"),mg_bytes)
            files.extend(DEST/(label+suffix) for suffix in (".json",".continuity.json.gz",".memory-rng.bin"));rows.append(row)
            print("R60_ARM="+p.canonical({k:v for k,v in row.items() if k!="measurements"}).decode(),flush=True)
    result=p.seal({"schema":"janus.causal.gradient.result.r60.v1","run":plan["run"],"plan_sha256":plan["sha256"],"gradient_updates":sum(q["gradient_updates"] for q in rows),"memory_gradient_evaluations":sum(q["memory_gradient_evaluations"] for q in rows),"matched_pairs":True,"arms":[{k:v for k,v in q.items() if k!="measurements"} for q in rows],"hold_control":{"losses":baseline,"gradient_updates":0},"eligible_across_both_seeds":[name for name in ARMS if all(q["gate"]["promote"] and q["additional_improved"] for q in rows if q["arm"]==name)],"predictive_routing":"HOLD_NOT_TRAINED","independent_ego_attestation":None,"authority":False,"production_promotion":False,"gs_delta":0})
    if atlas:
        need(len(rows)==len(SEEDS)*len(ARMS) and
             result["gradient_updates"]==plan["maximum_updates"] and
             result["memory_gradient_evaluations"]==result["gradient_updates"],"ATLAS_COMPLETE")
        controls={q["seed"]:q for q in rows if q["arm"]=="REPLAY"}
        comparison=[]
        for q in rows:
            ref=controls[q["seed"]]
            comparison.append({"seed":q["seed"],"arm":q["arm"],
                               "adaptive_nll_gain_vs_replay":ref["losses"]["adaptive"]-q["losses"]["adaptive"],
                               "anchor_nll_gain_vs_replay":ref["losses"]["anchor"]-q["losses"]["anchor"],
                               "additional_nll_gain_vs_replay":ref["losses"]["additional"]-q["losses"]["additional"],
                               "gain_per_training_cpu_second":(q["baseline"]["adaptive"]-q["losses"]["adaptive"])/(q["train_cpu_ns"]/1e9),
                               "protected_gate":q["gate"]["promote"],"source_receipt":q["sha256"]})
        result=p.seal({**{k:v for k,v in result.items() if k!="sha256"},
                       "schema":"janus.atlas.r9.gradient.result.v1","comparison":comparison,
                       "scope":"Historical matched research only; no independent MAAT, deployment, or method acceleration claim"})
    if predictive:
        result=p.seal({**{k:v for k,v in result.items() if k!="sha256"},"schema":"janus.causal.gradient.result.r61.v1","predictive_routing":"FROZEN_ADVISORY_OBSERVED","routing_predictor_sha256":router.evidence["sha256"],"predictor_training_updates":router.evidence["predictor_training_updates"],"routing_enabled":router.evidence["enabled"],"scope":"new seed evaluation, not new corpus or independent EGO; first-order memory proxy is not measured heldout loss"})
    if mixture:
        need(len(rows)==len(cohorts)*len(SEEDS)*len(ARMS) and result["gradient_updates"]==plan["maximum_updates"],"R62_COMPLETE")
        result=p.seal({**{k:v for k,v in result.items() if k not in ("sha256","eligible_across_both_seeds")},"schema":"janus.causal.gradient.result.r62a.v1","eligible_across_all_contexts":[a for a in ARMS if all(q["gate"]["promote"] and q["additional_improved"] for q in rows if q["arm"]==a)],"context_count":len(contexts),"cohort_count":len(cohorts),"predictive_routing":"HOLD_R61_FAILED; NEW_LABELS_ONLY","scope":"same protected evaluation streams, two disjoint registry training cohorts with shared suffix and shared memory; not unseen lifetime knowledge or independent EGO"})
    if acquisition:
        from tools.native_replay_acquisition_r62b import summarize_acquisition
        if knowledge:
            from tools.native_knowledge_acquisition_r64 import summarize_acquisition as summarize_knowledge
            evidence=summarize_knowledge(rows,plan)
        else:evidence=summarize_acquisition(rows,plan)
        result=p.seal({**{k:v for k,v in result.items() if k!="sha256"},"schema":"janus.causal.gradient.result.r62b.v1","acquisition":evidence,"predictive_routing":"HOLD_NO_INDEPENDENT_PREDICTOR","scope":"new cohort validation reserved before this trial; not lifetime-unseen; protected fixed losses and matched memory-only control; no production authority"})
    if hereditary:
        result=p.seal({**{k:v for k,v in result.items() if k!="sha256"},"schema":"janus.causal.gradient.result.r63.v1","predictive_routing":"ANALYTIC_ADAMW_LOOKAHEAD_NOT_LEARNED","predictor_training_updates":0,"analytic_preview_evaluations":sum(a["hereditary_routing"]["preview_evaluations"] for a in rows),"scope":"fresh seed matched trials on same reserved cohorts; train-only analytic per-layer routing, first-order proxy and measured heldout acquisition separately; no production authority"})
    if knowledge:
        if knowledge_dose:from tools.native_knowledge_dose_r64b import summarize_selection
        else:from tools.native_knowledge_acquisition_r64 import summarize_selection
        result=p.seal({**{k:v for k,v in result.items() if k!="sha256"},"schema":"janus.causal.gradient.result.r64.v1","matched_pairs":False,"matched_candidate_pools_and_memory_batches":True,"selection":summarize_selection(rows,plan),"ranking_backward_evaluations":sum(a["ranking_backward_evaluations_charged_to_context"] for a in rows if a["arm"]=="RANDOM_50"),"predictive_routing":"FROZEN_GRADIENT_ALIGNMENT_HEURISTIC_NOT_LEARNED","scope":"fixed train-only probe and candidate gradient ranking; same prior reserved evaluation, no new independent holdout or production authority"})
    if knowledge_dose:result=p.seal({**{k:v for k,v in result.items() if k!="sha256"},"schema":"janus.causal.gradient.result.r64b.v1","predictive_routing":"NOT_USED_MATCHED_DOSE","scope":"matched document exposure and replay dose; reused diagnostic validation, no independent EGO or production authority"})
    if hero:
        from tools.native_replay_acquisition_r62b import summarize_acquisition
        evidence=summarize_acquisition(rows,plan)
        records={(x["cohort"],x["seed"],x["arm"]):x for x in evidence["records"]}
        expected={(cohort["receipt"]["cohort"],seed,arm) for cohort,seed in contexts for arm in ARMS}
        need(set(records)==expected and len(rows)==len(expected),"HERO_COVERAGE")
        costs=[]
        for row in rows:
            r=records[(row["cohort"],row["seed"],row["arm"])]
            costs.append({**r,"train_cpu_ns":row["train_cpu_ns"],"train_wall_ns":row["train_wall_ns"],"own_relative_gain_per_cpu_second":r["own_gain"]/(row["train_cpu_ns"]/1e9)})
        eligible=evidence["eligible_acquisition_across_contexts"]
        # No best method unless it meets every protected/acquisition gate.
        # Aggregate gain and cost separately; retained negative arms are evidence.
        summary={}
        for arm in ARMS:
            rs=[x for x in costs if x["arm"]==arm]
            cpu=sum(x["train_cpu_ns"] for x in rs)/1e9
            summary[arm]={"contexts":len(rs),"acquisition_passes":sum(x["acquisition_pass"] for x in rs),"protected_passes":sum(x["protected_gate"] for x in rs),"mean_own_gain":sum(x["own_gain"] for x in rs)/len(rs),"sum_gain_per_cpu_second":sum(x["own_gain"] for x in rs)/cpu,"train_cpu_seconds":cpu,"admitted_across_contexts":arm in eligible}
        best=max(eligible,key=lambda a:summary[a]["sum_gain_per_cpu_second"]) if eligible else None
        result=p.seal({**{k:v for k,v in result.items() if k!="sha256"},"schema":"janus.hero.exhaustive.result.r2.v1","hero":{"declared_arms":list(ARMS),"expected_observations":len(expected),"observed":len(records),"coverage":len(records)/len(expected),"cost_records":costs,"arm_summary":summary,"best_observed_admissible_proxy":best,"independent_capability_gain":None,"selection_authority":False,"scope":"training-loop CPU only; sum relative byte NLL gains / sum CPU; no statistical superiority or heldout independence claim"},"scope":"all declared arms trained, exact matched batches and inherited optimizer, current frozen cohorts; not a historical replication if corpus changed; no production authority"})
    write(DEST/"result.json",result);h.publish(files+[DEST/"result.json"],atlas_active_parent=active_parent)
    print(("HERO_R2_MAIN_READBACK=" if hero else "R64B_MAIN_READBACK=" if knowledge_dose else "R64_MAIN_READBACK=" if knowledge else "R63_MAIN_READBACK=" if hereditary else "R62B_MAIN_READBACK=" if acquisition else "R62_MAIN_READBACK=" if mixture else "R61_MAIN_READBACK=" if predictive else "R60_MAIN_READBACK=")+p.canonical(result).decode(),flush=True)
if __name__=="__main__":
    import sys
    need(sys.argv[1:] in ([],["--atlas-r9"]),"R60_CLI")
    main(atlas=sys.argv[1:]==["--atlas-r9"])
