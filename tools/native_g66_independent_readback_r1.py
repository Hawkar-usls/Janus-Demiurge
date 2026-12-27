"""Independent read-only G66 research candidate evaluation.

No operational acquisition/application or full G67 exam is claimed.
Caller is a separate workflow_run, not the trainer; all measured values
are recomputed from immutable candidate/corpus/continuity bytes.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import torch
from janus_model import train_registry as native, eval_contract
from janus_model.extensions import native_continuity as continuity, native_portable as portable
from janus_model.extensions.generation67_proof import load_protocol, local_retention_alarm
from tools.native_g66_state_recovery_r1 import EXPECTED_G66, EXPECTED_MANIFEST, EXPECTED_SURVIVE

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def check(root, source_run, output):
    require(os.environ.get("GITHUB_ACTIONS")=="true"
            and os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
            and str(source_run)!=os.environ.get("GITHUB_RUN_ID"), "INDEPENDENT_RUN_REQUIRED")
    continuity.configure()
    plan=load_protocol()
    baseline=Path(plan["baseline"]["checkpoint_path"])
    require(continuity.filehash(baseline)==EXPECTED_G66, "PARENT_SHA")
    receipt_path=root/"training-receipt.json"
    receipt=json.loads(receipt_path.read_bytes())
    candidate_path=root/"candidate.pt"
    child_sha=continuity.filehash(candidate_path)
    require(receipt["status"]=="SHADOW_RESEARCH_ONLY" and receipt["production_authority"] is False
            and receipt["parent_checkpoint_sha256"]==EXPECTED_G66
            and receipt["candidate_checkpoint_sha256"]==child_sha and child_sha!=EXPECTED_G66,
            "CANDIDATE_BINDING")
    parent,_=native.load_checkpoint(baseline, expected_sha256=EXPECTED_G66)
    child,_=native.load_checkpoint(candidate_path, expected_sha256=child_sha)
    archive=root/"continuity"
    wrapper=json.loads((archive/"latest.json").read_bytes())
    manifest=wrapper["manifest"]
    ident=manifest["identity"]
    contract=eval_contract.contract_identity(eval_contract.DEFAULT_ANCHOR)
    paths={"train":root/"corpus/train.txt","holdout":root/"corpus/holdout.txt",
           "corpus":root/"corpus/corpus_manifest.json","anchor":eval_contract.DEFAULT_ANCHOR}
    require(ident["parent"]==EXPECTED_G66 and ident["optimizer_step_offset"]==24
            and ident["steps"]==12 and ident["g66_inherited_manifest_sha256"]==EXPECTED_MANIFEST
            and ident["g66_survive_capsule_sha256"]==EXPECTED_SURVIVE
            and ident["scope"]=="ARXIV_HEREDITARY_RESEARCH_ONLY"
            and all(ident[key]==continuity.filehash(path) for key,path in paths.items()),
            "CANDIDATE_INPUT_BINDING")
    runtime=continuity.fingerprint()
    require(all(ident["runtime"].get(k)==runtime.get(k) for k in
                ("torch","python","machine","threads","interop_threads","deterministic","mkldnn")),
            "COLD_RESTORE_RUNTIME_SEMANTICS")
    require(ident["g66_recovery_implementation_sha256"]==continuity.filehash(
        Path("tools/native_g66_state_recovery_r1.py")), "RECOVERY_CODE_BINDING")
    restore_model=type(child)(child.config)
    opt=torch.optim.AdamW(restore_model.parameters(),lr=ident["lr"],weight_decay=0.01)
    g=torch.Generator()
    source_state,_=continuity.read(archive,ident,manifest["sha256"])
    trace=continuity.restore(archive,ident,manifest["sha256"],restore_model,opt,g)
    rng_restoration_verified={
        "python_rng": __import__("random").getstate()==source_state["python_rng"],
        "torch_rng": torch.equal(torch.get_rng_state(),source_state["torch_rng"]),
        "batch_rng": torch.equal(g.get_state(),source_state["batch_rng"]),
    }
    require(all(rng_restoration_verified.values()),"RNG_RESTORE_MISMATCH")
    require(len(trace)==12 and {int(v["step"].item()) for v in opt.state.values()}=={36}
            and all(torch.equal(v,child.state_dict()[k]) for k,v in restore_model.state_dict().items()),
            "COLD_RESTORE_CHILD")
    # Independently verify the carried protection capsule against the immutable parent.
    from tools.native_g66_state_recovery_r1 import verify_survive_maps
    protection,protected_maps=verify_survive_maps(archive/"survive-maps",parent,return_maps=True)
    protected_parameter_drift={}
    with torch.no_grad():
        parent_params=dict(parent.named_parameters())
        child_params=dict(child.named_parameters())
        for kind in ("fisher","mas","combined"):
            weighted=0.0
            weight_total=0.0
            for name,importance in protected_maps[kind].items():
                delta=(child_params[name].detach().double()-parent_params[name].detach().double()).square()
                weighted+=float((importance*delta).sum().item())
                weight_total+=float(importance.sum().item())
            protected_parameter_drift[kind]={"weighted_squared_drift":weighted,"importance_total":weight_total,
                                             "normalized_weighted_squared_drift":weighted/weight_total if weight_total>0 else None}
    require(protection["capsule_sha256"]==EXPECTED_SURVIVE,"SURVIVE_CAPSULE")
    corpus=json.loads(paths["corpus"].read_bytes())
    require(corpus["evaluation_contract_sha256"]==contract["contract_sha256"]
            and corpus["anchor_is_training_source"] is False, "CORPUS_EVAL_FIREWALL")
    require(bool(native.arxiv_sampling_streams(corpus,paths["train"])), "ARXIV_PACK_RECHECK")
    result={}
    for role,key in (("anchor","anchor"),("adaptive","holdout")):
        s=native.tokens(paths[key])
        seed=int(contract[role]["seed"])
        a=native.eval_loss(parent,s,native.EVAL_BATCHES,native.EVAL_BATCH_SIZE,seed)
        b=native.eval_loss(child,s,native.EVAL_BATCHES,native.EVAL_BATCH_SIZE,seed)
        result[role]={"parent_loss":a,"candidate_loss":b,"relative_regression":(b-a)/a}
    limit=plan["frozen_contracts"]["protected_relative_regression_max"]
    violation=any(x["relative_regression"]>limit for x in result.values())
    report=portable.seal({
        "schema":"janus.native.g66.independent_research_readback.r1",
        "source_run":str(source_run),"exam_run":os.environ["GITHUB_RUN_ID"],
        "parent_checkpoint_sha256":EXPECTED_G66,"candidate_checkpoint_sha256":child_sha,
        "producer_receipt_sha256":continuity.filehash(receipt_path),
        "candidate_continuity_manifest_sha256":manifest["sha256"],
        "input_hashes":{k:continuity.filehash(v) for k,v in paths.items()},
        "exam_implementation_sha256":continuity.filehash(Path(__file__)),
        "cold_restore":"PASS","rng_restoration_verified":rng_restoration_verified,"new_trace_records":12,"optimizer_steps":36,
        "protection_capsule_verified":True,"protected_parameter_drift":protected_parameter_drift,
        "protected_parameter_drift_scope":"PARAMETER_SENSITIVITY_DIAGNOSTIC_NOT_PROTECTED_SKILL_REPLAY",
        "protected_relative_regression_limit":limit,
        "independent_loss_readback":result,"local_retention_alarm":violation,
        "status":"FAIL" if violation else "HOLD",
        "exams":{"ACQUISITION":"HOLD","APPLICATION":"HOLD","AUTONOMY":"HOLD",
                 "RETENTION":"FAIL" if violation else "HOLD","HEREDITY":"HOLD"},
        "scope":"INDEPENDENT_COLD_RESTORE_AND_FROZEN_LOSS_READBACK_ONLY",
        "full_independent_maat_complete":False,"production_authority":False,"gs_delta":0})
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
    print("G66_INDEPENDENT_RESEARCH_READBACK="+json.dumps(report,sort_keys=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--artifact-dir",type=Path,required=True)
    p.add_argument("--source-run",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    check(a.artifact_dir,a.source_run,a.out)
if __name__=="__main__":
    main()
