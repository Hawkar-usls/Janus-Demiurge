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
if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--cold-restore"]:cold_restore()
    else:main()
