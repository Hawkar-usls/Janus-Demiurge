"""Independent G68 versus founder G67 frozen-anchor SURVIVE diagnostic.

Never conflates a local loss comparison with five-exam MAAT or retrocausality.
"""
import json
import os
from pathlib import Path
from janus_model import train_registry as native, eval_contract
from janus_model.extensions import native_continuity as continuity, native_portable as portable

G67="f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba"
G68="955f45f84e4ed7c1b98ce8fb1ca8d2d5eeac19fae5d7adf6539f215ea809bd5a"
def main():
    if os.getenv("GITHUB_ACTIONS")!="true" or os.getenv("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge":
        raise RuntimeError("INDEPENDENT_GITHUB_ACTIONS_REQUIRED")
    root=Path("runtime/g68-independent")
    p=root/"founder/candidate.pt"
    c=root/"descendant/candidate.pt"
    if native.sha256_file(p)!=G67 or native.sha256_file(c)!=G68:
        raise RuntimeError("IMMUTABLE_CANDIDATE_IDENTITY_MISMATCH")
    founder,_=native.load_checkpoint(p,expected_sha256=G67)
    child,_=native.load_checkpoint(c,expected_sha256=G68)
    anchor=eval_contract.DEFAULT_ANCHOR
    contract=eval_contract.contract_identity(anchor)
    stream=native.tokens(anchor)
    seed=int(contract["anchor"]["seed"])
    a=native.eval_loss(founder,stream,native.EVAL_BATCHES,native.EVAL_BATCH_SIZE,seed)
    b=native.eval_loss(child,stream,native.EVAL_BATCHES,native.EVAL_BATCH_SIZE,seed)
    regression=(b-a)/a
    threshold=0.0005
    violation=regression>threshold
    result=portable.seal({"schema":"janus.g68.independent_survive_maat_entry.r1",
      "generation":68,"parent_generation":67,"parent_sha256":G67,"candidate_sha256":G68,
      "producer_run":"52130957126","independent_run":os.environ["GITHUB_RUN_ID"],
      "anchor_sha256":native.sha256_file(anchor),"evaluation_contract_sha256":contract["contract_sha256"],
      "anchor_parent_loss":a,"anchor_candidate_loss":b,"relative_regression":regression,
      "relative_regression_limit":threshold,
      "anchor_nonregression":"FAIL" if violation else "PASS_LOCAL_METRIC_ONLY",
      "survive_status":"FAIL" if violation else "HOLD",
      "maat_exams":{k:"HOLD" for k in ("ACQUISITION","RETENTION","APPLICATION","HEREDITY","AUTONOMY")},
      "maat_status":"HOLD","temporal_prediction_status":"NOT_TESTED",
      "physical_retrocausality":"NOT_ESTABLISHED","promotion_authority":False,
      "reason":"ANCHOR_REGRESSION" if violation else "INDEPENDENT_PROTECTED_SKILL_REPLAY_AND_FIVE_MAAT_EXAMS_MISSING"})
    out=root/"survive-maat.json"
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(result,sort_keys=True))

def cold_restore():
    """Independent new runner: exact existing G68 weights, AdamW and RNG only."""
    import random
    import torch
    def need(ok,reason):
        if not ok:raise ValueError(reason)
    need(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge","ACTIONS_ONLY")
    continuity.configure()
    root=Path("runtime/g68-independent")
    source=root/"descendant"; checkpoint=source/"candidate.pt"
    need(native.sha256_file(root/"founder/candidate.pt")==G67 and native.sha256_file(checkpoint)==G68,"EXACT_CHECKPOINTS")
    receipt=json.loads((source/"generation-receipt.json").read_bytes())
    seal=json.loads((source/"continuity/latest-receipt.json").read_bytes())
    manifest=json.loads((source/"continuity/latest.json").read_bytes())["manifest"]
    founder_manifest=json.loads((root/"founder/continuity/latest.json").read_bytes())["manifest"]
    need(portable.verify(receipt) and portable.verify(seal) and portable.verify(manifest) and portable.verify(founder_manifest),"SEALED_RECEIPTS")
    ident=manifest["identity"]
    need(receipt["schema"]=="janus.native.g68.founder_descent.r1" and receipt["generation"]==68
         and receipt["parent_generation"]==67 and receipt["status"]=="SHADOW_RESEARCH_ONLY"
         and receipt["source_run"]=="51458053365" and receipt["founder_sha256"]==G67
         and receipt["candidate_sha256"]==G68 and receipt["optimizer_step_before"]==36
         and receipt["optimizer_step_after"]==48 and receipt["new_gradient_updates"]==12
         and receipt["founder_continuity_manifest_sha256"]==founder_manifest["sha256"]
         and receipt["descendant_continuity_manifest_sha256"]==manifest["sha256"]
         and receipt["descendant_continuity_receipt_sha256"]==seal["sha256"]
         and receipt["production_authority"] is False and receipt["champion_modified"] is False,
         "DESCENDANT_RECEIPT_BINDING")
    need(ident["parent"]==G67 and ident["optimizer_step_offset"]==36 and manifest["step"]==12 and ident["steps"]==12
         and seal["step"]==seal["target"]==12 and seal["manifest_sha256"]==manifest["sha256"]
         and seal["payload_sha256"]==manifest["payload_sha256"]
         and seal["identity_sha256"]==portable.digest(portable.canonical(ident))
         and seal["promotion_authority"] is False and manifest["promotion_authority"] is False,
         "CONTINUITY_BINDING")
    need(ident["train"]==receipt["training_corpus_sha256"] and ident["holdout"]==receipt["holdout_sha256"]
         and ident["corpus"]==native.sha256_file(source/"corpus/corpus_manifest.json"),
         "CORPUS_COMMITMENT_BINDING")
    child,_=native.load_checkpoint(checkpoint,expected_sha256=G68)
    need(ident["config"]==child.config.to_dict(),"DESCENDANT_CONFIG")
    restored=type(child)(child.config)
    optimizer=torch.optim.AdamW(restored.parameters(),lr=7.5e-6,weight_decay=0.01)
    generator=torch.Generator()
    state,_=continuity.read(source/"continuity",ident,manifest["sha256"])
    need(seal["trace_sha256"]==portable.digest(portable.canonical(state["trace"])),"TRACE_BINDING")
    trace=continuity.restore(source/"continuity",ident,manifest["sha256"],restored,optimizer,generator)
    need(len(trace)==12 and trace==state["trace"],"RESTORED_TRACE")
    need(all(torch.equal(v,child.state_dict()[k]) and torch.equal(v,state["model"][k])
             for k,v in restored.state_dict().items()),"RESTORED_TENSORS")
    current=optimizer.state_dict()
    expected=state["optimizer"]
    need(current["param_groups"]==expected["param_groups"] and set(current["state"])==set(expected["state"]),
         "ADAMW_GROUPS")
    for k,v in current["state"].items():
        need(set(v)==set(expected["state"][k]) and all(torch.equal(v[n],expected["state"][k][n]) for n in v),
             "ADAMW_MOMENTS")
    need({int(v["step"].item()) for v in current["state"].values()}=={48},"ADAMW_STEP")
    need(random.getstate()==state["python_rng"] and torch.equal(torch.get_rng_state(),state["torch_rng"])
         and torch.equal(generator.get_state(),state["batch_rng"]),"RNG_RESTORE")
    need(native.sha256_file(checkpoint)==G68 and native.sha256_file(root/"founder/candidate.pt")==G67,"CHECKPOINT_DRIFT")
    now=continuity.fingerprint()
    runtime=ident["runtime"]
    keys=("torch","python","machine","threads","interop_threads","deterministic","mkldnn")
    mismatch=[k for k in keys if runtime.get(k)!=now.get(k)]
    result=portable.seal({"schema":"janus.g68.independent_cold_restore.r1",
       "status":"EXACT_SERIALIZED_STATE_RESTORED_HOLD_MAAT",
       "generation":68,"parent_generation":67,"parent_sha256":G67,"candidate_sha256":G68,
       "producer_run":"52130957126","producer_artifact_id":17985380377,
       "independent_run":os.environ["GITHUB_RUN_ID"],"manifest_sha256":manifest["sha256"],
       "continuity_receipt_sha256":seal["sha256"],"producer_receipt_sha256":receipt["sha256"],
       "source_trace_sha256":seal["trace_sha256"],"optimizer_step":48,"restored_trace_entries":12,
       "weights_restored":True,"adamw_restored":True,"python_rng_restored":True,
       "torch_rng_restored":True,"batch_rng_restored":True,
       "survive_maps_restored":False,"survive_maps_present_in_serialized_state":False,
       "runtime_semantics_mismatch":mismatch,"same_cpu_model":runtime.get("cpu",{}).get("model name")==now.get("cpu",{}).get("model name"),
       "bitwise_future_training_reproducibility_established":False,
       "source_exclusion_proven":False,"heredity_maat":"HOLD","maat_status":"HOLD","survive_status":"HOLD",
       "gradient_updates":0,"new_candidate_created":False,"promotion_authority":False,
       "scope":"Exact byte-state restoration from separately produced artifact, not an independent replay of historical gradients or all HEREDITY exams."})
    with (root/"cold-restore.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2);f.write("\n")
    print("G68_COLD_RESTORE",json.dumps(result,sort_keys=True),flush=True)

def recover_survive_custody():
    """Recover original G66 protection bytes carried by G67, without changing G68.

    The maps are ancestral sensitivity evidence, not a historical G68 gradient
    receipt or a protected-skill exam. Keep the old checkpoint immutable.
    """
    import shutil
    import torch
    from tools.native_g66_state_recovery_r1 import (
        EXPECTED_G66, EXPECTED_SURVIVE, EXPECTED_SURVIVE_HEAD, verify_survive_maps,
    )
    from janus_model.extensions.generation67_proof import load_protocol

    def need(ok, reason):
        if not ok:
            raise ValueError(reason)

    need(os.getenv("GITHUB_ACTIONS")=="true" and
         os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and
         os.getenv("GITHUB_RUN_ID") not in (None,"50774519602","51458053365","52130957126"),
         "INDEPENDENT_RUN_REQUIRED")
    continuity.configure()
    root=Path("runtime/g68-independent")
    p=root/"founder/candidate.pt"
    c=root/"descendant/candidate.pt"
    baseline=Path(load_protocol()["baseline"]["checkpoint_path"])
    need(native.sha256_file(p)==G67 and native.sha256_file(c)==G68 and
         native.sha256_file(baseline)==EXPECTED_G66,"EXACT_LINEAGE")
    g66,_=native.load_checkpoint(baseline,expected_sha256=EXPECTED_G66)
    g67,_=native.load_checkpoint(p,expected_sha256=G67)
    g68,_=native.load_checkpoint(c,expected_sha256=G68)
    founder=root/"founder/continuity"
    original=root/"ancestor/survive-maps"
    carried=founder/"survive-maps"
    fm=json.loads((founder/"latest.json").read_bytes())["manifest"]
    fr=json.loads((founder/"latest-receipt.json").read_bytes())
    producer=json.loads((root/"founder/training-receipt.json").read_bytes())
    cold=json.loads((root/"cold-restore.json").read_bytes())
    dm=json.loads((root/"descendant/continuity/latest.json").read_bytes())["manifest"]
    generation=json.loads((root/"descendant/generation-receipt.json").read_bytes())
    need(all(portable.verify(v) for v in (fm,fr,cold,dm,generation)),
         "SEALED_LINEAGE")
    need(fm["identity"]["parent"]==EXPECTED_G66 and fm["identity"]["steps"]==12 and
         fm["identity"]["optimizer_step_offset"]==24 and
         fm["identity"]["g66_survive_capsule_sha256"]==EXPECTED_SURVIVE and
         fm["identity"]["g66_gradient_rule"]=="GRADIENT_DIVIDED_BY_ONE_PLUS_NORMALIZED_COMBINED_FISHER_MAS" and
         fr["manifest_sha256"]==fm["sha256"] and fr["step"]==fr["target"]==12 and
         producer["continuity"]["receipt"]==fr and
         producer["parent_checkpoint_sha256"]==EXPECTED_G66 and
         producer["candidate_checkpoint_sha256"]==G67 and
         producer["production_authority"] is False and
         producer["status"]=="SHADOW_RESEARCH_ONLY","FOUNDER_CAPSULE_BINDING")
    need(generation["founder_sha256"]==G67 and generation["candidate_sha256"]==G68 and
         generation["founder_continuity_manifest_sha256"]==fm["sha256"] and
         generation["descendant_continuity_manifest_sha256"]==dm["sha256"] and
         cold["candidate_sha256"]==G68 and cold["parent_sha256"]==G67 and
         cold["manifest_sha256"]==dm["sha256"] and cold["independent_run"]==os.environ["GITHUB_RUN_ID"] and
         cold["optimizer_step"]==48 and cold["gradient_updates"]==0 and
         cold["survive_maps_present_in_serialized_state"] is False,
         "CURRENT_COLD_RESTORE_BINDING")
    names=("capsule.json","source-manifest.json","receipt.json",
           "maps/fisher.json.gz","maps/mas.json.gz","maps/combined.json.gz","maps/anchor.json.gz")
    hashes={}
    for name in names:
        a,b=original/name,carried/name
        need(not a.is_symlink() and not b.is_symlink() and a.is_file() and b.is_file(),
             "PROTECTION_FILE")
        hashes[name]=native.sha256_file(a)
        need(hashes[name]==native.sha256_file(b),"ANCESTOR_FOUNDER_BYTE_MISMATCH")
    protection,maps=verify_survive_maps(carried,g66,return_maps=True)
    need(protection["capsule_sha256"]==EXPECTED_SURVIVE and
         protection["source_head"]==EXPECTED_SURVIVE_HEAD,"CAPSULE_PIN")
    named=[dict(m.named_parameters()) for m in (g66,g67,g68)]
    for m in named[1:]:
        need(set(m)==set(named[0]) and all(m[k].shape==v.shape and m[k].dtype==v.dtype
             for k,v in named[0].items()),"DESCENDANT_PARAMETER_COMPATIBILITY")
    # A read-only sensitivity diagnostic, not a SURVIVE acceptance threshold.
    drift={}
    with torch.no_grad():
        for label,m in zip(("G67","G68"),named[1:]):
            drift[label]={}
            for kind in ("fisher","mas","combined"):
                den=sum(float(w.sum()) for w in maps[kind].values())
                num=sum(float((w*(m[k].detach().double()-maps["anchor"][k].double()).square()).sum())
                        for k,w in maps[kind].items())
                need(den>0 and __import__("math").isfinite(num),"FINITE_DRIFT")
                drift[label][kind]=num/den
    destination=root/"recovered-protection"
    (destination/"maps").mkdir(parents=True,exist_ok=False)
    for name in names:
        dest=destination/name
        with dest.open("xb") as f:
            with (carried/name).open("rb") as src:
                shutil.copyfileobj(src,f)
        need(native.sha256_file(dest)==hashes[name],"RECOVERED_BYTE_MISMATCH")
    need(native.sha256_file(p)==G67 and native.sha256_file(c)==G68 and
         native.sha256_file(baseline)==EXPECTED_G66,"LINEAGE_DRIFT")
    result=portable.seal({"schema":"janus.g68.ancestral_survive_custody.r1",
        "status":"ANCESTRAL_MAP_BYTES_RECOVERED_HOLD_SURVIVE_MAAT",
        "ancestor_sha256":EXPECTED_G66,"parent_sha256":G67,"candidate_sha256":G68,
        "ancestor_run":50774519602,"ancestor_artifact_id":17425907272,
        "founder_run":51458053365,"founder_artifact_id":17715578222,
        "descendant_run":52130957126,"descendant_artifact_id":17985380377,
        "independent_run":os.environ["GITHUB_RUN_ID"],
        "founder_continuity_sha256":fm["sha256"],"descendant_continuity_sha256":dm["sha256"],
        "cold_restore_sha256":cold["sha256"],"capsule":protection,"file_sha256":hashes,
        "maps_recovered_from_verified_ancestry":True,"descendant_parameter_schema_compatible":True,
        "original_anchor_unchanged":True,"normalized_weighted_parameter_drift":drift,
        "historical_descendant_maps_applied_proven":False,"survive_maps_restored":False,
        "descendant_checkpoint_or_state_modified":False,"protected_skill_replay":"HOLD",
        "training_authorized":False,"source_admission":"HOLD","survive_status":"HOLD",
        "maat_status":"HOLD","promotion_authority":False,"gradient_updates":0,
        "scope":"Byte-identical ancestral protection sidecar, not proof of historical G68 map usage or full protected skill retention."})
    with (root/"survive-custody.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2);f.write("\n")
    print("G68_ANCESTRAL_SURVIVE_CUSTODY",json.dumps(result,sort_keys=True),flush=True)

def verify_trainer_protection_binding():
    """Read-only binding of real G68 and recovered ancestral maps to trainer."""
    import inspect
    import random
    import torch
    from tools.janus_g68_founder_descent_r1 import bind_survive_transform,SURVIVE_RULE
    if (os.getenv("GITHUB_ACTIONS")!="true" or
        os.getenv("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge"):
        raise RuntimeError("ACTIONS_ONLY")
    continuity.configure()
    root=Path("runtime/g68-independent")
    p=root/"descendant/candidate.pt"
    if native.sha256_file(p)!=G68:
        raise ValueError("G68_IDENTITY")
    custody=json.loads((root/"survive-custody.json").read_bytes())
    cold=json.loads((root/"cold-restore.json").read_bytes())
    if (not portable.verify(custody) or not portable.verify(cold) or
        custody["candidate_sha256"]!=G68 or custody["cold_restore_sha256"]!=cold["sha256"] or
        custody["independent_run"]!=os.environ["GITHUB_RUN_ID"] or
        custody["training_authorized"] is not False or custody["source_admission"]!="HOLD"):
        raise ValueError("G68_CUSTODY_BINDING")
    model,_=native.load_checkpoint(p,expected_sha256=G68)
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    if any(v.grad is not None for v in model.parameters()):
        raise ValueError("UNEXPECTED_GRADIENT")
    python_rng,torch_rng=random.getstate(),torch.get_rng_state()
    transform,info=bind_survive_transform(model,root/"recovered-protection")
    if random.getstate()!=python_rng or not torch.equal(torch.get_rng_state(),torch_rng):
        raise ValueError("PROTECTION_BINDING_RNG_DRIFT")
    if (info["rule"]!=SURVIVE_RULE or
        info["capsule_sha256"]!=custody["capsule"]["capsule_sha256"] or
        info["protection_file_sha256"]!=custody["file_sha256"] or
        info["parameter_tensors"]!=custody["capsule"]["parameter_tensors"] or
        "gradient_transform" not in inspect.signature(native.maat_guarded_step).parameters):
        raise ValueError("PROTECTION_CONSUMER_BINDING")
    # No synthetic gradients: refuse the actual cold model with absent grads.
    try:
        transform(model)
    except ValueError as exc:
        if str(exc)!="SURVIVE_COMPLETE_FINITE_GRADIENT_REQUIRED":
            raise
    else:
        raise ValueError("ABSENT_GRADIENT_NOT_REJECTED")
    if (transform.applied_calls!=0 or any(v.grad is not None for v in model.parameters()) or
        any(not torch.equal(v,before[k]) for k,v in model.state_dict().items()) or
        native.sha256_file(p)!=G68):
        raise ValueError("READ_ONLY_BINDING_CHANGED_STATE")
    result=portable.seal({
        "schema":"janus.g68.native_trainer_protection_binding.r1",
        "status":"VERIFIED_REAL_MAP_TRANSFORM_BINDING_HOLD_TRAINING",
        "candidate_sha256":G68,"parent_sha256":G67,
        "independent_run":os.environ["GITHUB_RUN_ID"],
        "custody_sha256":custody["sha256"],"protection":info,
        "consumer":"tools/janus_g68_founder_descent_r1.py -> janus_model.train_registry.maat_guarded_step",
        "trainer_implementation_sha256":native.sha256_file(Path("tools/janus_g68_founder_descent_r1.py")),
        "numerical_guard_implementation_sha256":native.sha256_file(Path("janus_model/train_registry.py")),
        "absent_gradient_rejected":True,"checkpoint_changed":False,"rng_unchanged":True,"gradient_updates":0,
        "training_authorized":False,"source_admission":"HOLD","survive_status":"HOLD",
        "maat_status":"HOLD","promotion_authority":False,
        "scope":"Real G68 parameter/map binding and absent-gradient refusal, not gradient execution, historical G68 protection, or independent source admission."})
    with (root/"trainer-protection-binding.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2);f.write("\n")
    print("NATIVE_TRAINER_SURVIVE_BINDING",json.dumps(result,sort_keys=True),flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--cold-restore"]:cold_restore()
    elif sys.argv[1:]==["--recover-survive-custody"]:recover_survive_custody()
    elif sys.argv[1:]==["--train-protection-binding"]:verify_trainer_protection_binding()
    else:main()
